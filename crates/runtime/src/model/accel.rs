//! Where the model's large products run when the device has kernels for
//! them. The graph in `forward.rs` does not change: it asks for products,
//! and they are computed here on the device or there on the processor.
//!
//! Three things go to the device, each as one batch per call:
//!
//! - the big projections of a layer. A tensor the file stores as Q8_0 is
//!   used in place. The ones stored in other formats are expanded once,
//!   at load, and kept as halves, so the hot path has two kernels and not
//!   seven. A half keeps eleven bits of every weight, far finer than the
//!   four to six bits those formats store, and it is the one place the
//!   device path's weights differ from the file's;
//! - a position's whole mixture of experts, on the file's own bytes;
//! - the output head.

pub(crate) use imp::*;

/// An IEEE half from a float, rounding to nearest, ties to even.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let round = |kept: u32, rest: u32, half: u32| -> u16 {
        let up = rest > half || (rest == half && kept & 1 == 1);
        (kept + u32::from(up)) as u16
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // A subnormal half: the implicit one becomes a stored bit.
        let m = (man | 0x0080_0000) >> (1 - e);
        return sign | round(m >> 13, m & 0x1fff, 0x1000);
    }
    // A carry out of the mantissa moves into the exponent, as it should.
    sign | round(((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod imp {
    use std::sync::{Arc, Mutex};

    use llisp_engine::Result;

    use super::f32_to_f16;
    use crate::{
        gpu::{Floats, Gpu, Weights},
        model::mmap::Mmap,
        quant::Format,
    };

    /// A matrix on the device, in Q8_0 or as halves.
    pub(crate) struct DevMatrix {
        pub(in crate::model) weights: Weights,
        pub(in crate::model) format: Format,
    }

    /// An expert tensor on the device, in the file's format.
    pub(crate) struct DevExperts {
        pub(in crate::model) weights: Weights,
    }

    struct Scratch {
        x: Floats,
        y: Floats,
        gate_up: Floats,
        hidden: Floats,
        down: Floats,
        weights: Floats,
        out: Floats,
    }

    pub(crate) struct Accel {
        pub(in crate::model) gpu: Gpu,
        scratch: Mutex<Scratch>,
    }

    /// Room for the inputs of one batch of projections.
    const X_LEN: usize = 8 * 4096;

    impl Accel {
        /// The device, unless there is none or `LLISP_CPU` asks for the
        /// plain path.
        pub(crate) fn open(vocab: usize, n_embd: usize, n_ff: usize, used: usize) -> Option<Accel> {
            if std::env::var_os("LLISP_CPU").is_some() {
                return None;
            }
            let gpu = Gpu::new().ok()?;
            let scratch = Scratch {
                x: gpu.floats(X_LEN).ok()?,
                y: gpu.floats(vocab.max(8 * 4096)).ok()?,
                gate_up: gpu.floats(used * 2 * n_ff).ok()?,
                hidden: gpu.floats(used * n_ff).ok()?,
                down: gpu.floats(used * n_embd).ok()?,
                weights: gpu.floats(used).ok()?,
                out: gpu.floats(n_embd).ok()?,
            };
            Some(Accel {
                gpu,
                scratch: Mutex::new(scratch),
            })
        }

        pub(crate) fn name(&self) -> String {
            self.gpu.name()
        }

        pub(crate) fn has(&self, format: Format) -> bool {
            self.gpu.has(format)
        }

        fn view(&self, map: &Arc<Mmap>, start: usize, len: usize) -> Result<Weights> {
            let owner: Arc<dyn Send + Sync> = Arc::clone(map) as Arc<dyn Send + Sync>;
            // SAFETY: `map` is a whole-file mapping, page-aligned and
            // read-only, and `owner` keeps it mapped; `start..start + len`
            // was checked to lie inside it by the loader.
            unsafe { self.gpu.weights_in(owner, map.as_ptr(), start, len) }
        }

        /// A matrix the file stores as Q8_0, used where it lies.
        pub(crate) fn matrix_in_file(
            &self,
            map: &Arc<Mmap>,
            start: usize,
            len: usize,
            format: Format,
        ) -> Result<DevMatrix> {
            Ok(DevMatrix {
                weights: self.view(map, start, len)?,
                format,
            })
        }

        /// A matrix given as floats, row after row, kept as halves.
        pub(crate) fn matrix_from(&self, values: &[f32]) -> Result<DevMatrix> {
            let mut bytes = vec![0u8; values.len() * 2];
            let threads = std::thread::available_parallelism().map_or(4, usize::from);
            let per = values.len().div_ceil(threads).max(1);
            std::thread::scope(|scope| {
                for (values, bytes) in values.chunks(per).zip(bytes.chunks_mut(per * 2)) {
                    scope.spawn(move || {
                        for (value, half) in values.iter().zip(bytes.chunks_exact_mut(2)) {
                            half.copy_from_slice(&f32_to_f16(*value).to_le_bytes());
                        }
                    });
                }
            });
            Ok(DevMatrix {
                weights: self.gpu.weights_from(&bytes)?,
                format: Format::F16,
            })
        }

        pub(crate) fn experts_in_file(
            &self,
            map: &Arc<Mmap>,
            start: usize,
            len: usize,
        ) -> Result<DevExperts> {
            Ok(DevExperts {
                weights: self.view(map, start, len)?,
            })
        }

        /// `W x` for each job, all in one batch: (matrix, rows, cols, x).
        pub(crate) fn products(
            &self,
            jobs: &[(&DevMatrix, usize, usize, &[f32])],
        ) -> Result<Vec<Vec<f32>>> {
            let mut scratch = self.scratch.lock().expect("the scratch lock");
            let scratch = &mut *scratch;
            let mut batch = self.gpu.batch()?;
            let (mut x_at, mut y_at) = (0, 0);
            let mut places = Vec::with_capacity(jobs.len());
            for &(matrix, rows, cols, x) in jobs {
                assert_eq!(x.len(), cols);
                assert!(x_at + cols <= scratch.x.len() && y_at + rows <= scratch.y.len());
                scratch.x.get_mut()[x_at..x_at + cols].copy_from_slice(x);
                batch.matvec(
                    matrix.format,
                    &matrix.weights,
                    0,
                    rows,
                    cols,
                    1.0,
                    (&scratch.x, x_at),
                    (&scratch.y, y_at),
                )?;
                places.push((y_at, rows));
                x_at += cols;
                y_at += rows;
            }
            batch.run()?;
            let y = scratch.y.get();
            Ok(places
                .into_iter()
                .map(|(at, rows)| y[at..at + rows].to_vec())
                .collect())
        }

        /// One position's mixture of experts: for each chosen expert,
        /// gate and up, the activation, down; then their weighted sum.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn experts(
            &self,
            gate_up: (&DevExperts, Format, Option<&[f32]>),
            down: (&DevExperts, Format, Option<&[f32]>),
            chosen: &[usize],
            weights: &[f32],
            x: &[f32],
            n_ff: usize,
            situ: (f32, f32),
        ) -> Result<Vec<f32>> {
            let mut scratch = self.scratch.lock().expect("the scratch lock");
            let scratch = &mut *scratch;
            let e = x.len();
            let used = chosen.len();
            scratch.x.get_mut()[..e].copy_from_slice(x);
            scratch.weights.set(weights);
            let gate_up_bytes = gate_up.1.expert_bytes(e, 2 * n_ff);
            let down_bytes = down.1.expert_bytes(n_ff, e);
            let scale = |scales: Option<&[f32]>, expert: usize| scales.map_or(1.0, |s| s[expert]);
            let mut batch = self.gpu.batch()?;
            for (slot, &expert) in chosen.iter().enumerate() {
                batch.matvec(
                    gate_up.1,
                    &gate_up.0.weights,
                    expert * gate_up_bytes,
                    2 * n_ff,
                    e,
                    scale(gate_up.2, expert),
                    (&scratch.x, 0),
                    (&scratch.gate_up, slot * 2 * n_ff),
                )?;
            }
            batch.situ(
                &scratch.gate_up,
                &scratch.hidden,
                used,
                n_ff,
                situ.0,
                situ.1,
            )?;
            for (slot, &expert) in chosen.iter().enumerate() {
                batch.matvec(
                    down.1,
                    &down.0.weights,
                    expert * down_bytes,
                    e,
                    n_ff,
                    scale(down.2, expert),
                    (&scratch.hidden, slot * n_ff),
                    (&scratch.down, slot * e),
                )?;
            }
            batch.weighted_sum(&scratch.down, &scratch.weights, &scratch.out, used, e)?;
            batch.run()?;
            Ok(scratch.out.get()[..e].to_vec())
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod imp {
    use std::{convert::Infallible, sync::Arc};

    use llisp_engine::Result;

    use crate::{model::mmap::Mmap, quant::Format};

    /// There is no device layer for this platform yet, so none of these
    /// can exist: every product runs on the processor.
    pub(crate) struct DevMatrix(Infallible);
    pub(crate) struct DevExperts(Infallible);
    pub(crate) struct Accel(Infallible);

    type Scaled<'a> = (&'a DevExperts, Format, Option<&'a [f32]>);

    impl Accel {
        pub(crate) fn open(_: usize, _: usize, _: usize, _: usize) -> Option<Accel> {
            None
        }

        pub(crate) fn name(&self) -> String {
            match self.0 {}
        }

        pub(crate) fn has(&self, _: Format) -> bool {
            match self.0 {}
        }

        pub(crate) fn matrix_in_file(
            &self,
            _: &Arc<Mmap>,
            _: usize,
            _: usize,
            _: Format,
        ) -> Result<DevMatrix> {
            match self.0 {}
        }

        pub(crate) fn matrix_from(&self, _: &[f32]) -> Result<DevMatrix> {
            match self.0 {}
        }

        pub(crate) fn experts_in_file(
            &self,
            _: &Arc<Mmap>,
            _: usize,
            _: usize,
        ) -> Result<DevExperts> {
            match self.0 {}
        }

        pub(crate) fn products(
            &self,
            _: &[(&DevMatrix, usize, usize, &[f32])],
        ) -> Result<Vec<Vec<f32>>> {
            match self.0 {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn experts(
            &self,
            _: Scaled,
            _: Scaled,
            _: &[usize],
            _: &[f32],
            _: &[f32],
            _: usize,
            _: (f32, f32),
        ) -> Result<Vec<f32>> {
            match self.0 {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f16_to_f32;

    #[test]
    fn halves_round_trip_and_round_to_nearest_even() {
        for bits in (0..=0xffffu32).step_by(7) {
            let half = bits as u16;
            let value = f16_to_f32(half);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(value), half, "{half:#06x}");
        }
        // Halfway between 1.0 and the next half: ties go to the even one.
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_f16(1e10), 0x7c00);
    }
}
