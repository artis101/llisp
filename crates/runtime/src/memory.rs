//! The memory planner. Device memory is shared with the CPU and, on a
//! Jetson, cannot swap, so a config is checked against the device before
//! anything loads.

use std::fmt;

pub const GIB: u64 = 1 << 30;

/// What must stay free under load.
pub const RESERVE: u64 = 3 * GIB / 2;

/// One thing that takes memory, as reported on the metrics endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// All memory on the device.
    pub total: u64,
    pub parts: Vec<Part>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverBudget {
    pub free: u64,
    /// The part to shrink first: the largest one.
    pub shrink: String,
}

impl fmt::Display for OverBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "this config leaves {:.2} GiB free and {:.2} GiB must stay free; shrink `{}`",
            self.free as f64 / GIB as f64,
            RESERVE as f64 / GIB as f64,
            self.shrink
        )
    }
}

impl std::error::Error for OverBudget {}

impl Plan {
    pub fn used(&self) -> u64 {
        self.parts.iter().map(|part| part.bytes).sum()
    }

    /// Refuse a config whose estimated peak leaves less than the reserve
    /// free, and say which part to shrink.
    pub fn check(&self) -> Result<(), OverBudget> {
        let free = self.total.saturating_sub(self.used());
        if free >= RESERVE {
            return Ok(());
        }
        let shrink = self
            .parts
            .iter()
            .max_by_key(|part| part.bytes)
            .map(|part| part.name.clone())
            .unwrap_or_default();
        Err(OverBudget { free, shrink })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gib(value: f64) -> u64 {
        (value * GIB as f64) as u64
    }

    fn reference_device(kv: f64) -> Plan {
        Plan {
            total: gib(15.29),
            parts: vec![
                Part {
                    name: "weights".into(),
                    bytes: gib(9.16),
                },
                Part {
                    name: "projector".into(),
                    bytes: gib(0.32),
                },
                Part {
                    name: "embedding".into(),
                    bytes: gib(0.17),
                },
                Part {
                    name: "kv and buffers".into(),
                    bytes: gib(kv),
                },
            ],
        }
    }

    #[test]
    fn todays_reference_device_fits() {
        assert!(reference_device(3.3).check().is_ok());
    }

    #[test]
    fn a_config_that_eats_the_reserve_is_refused_by_name() {
        let refused = reference_device(4.5).check().unwrap_err();
        assert!(refused.free < RESERVE);
        assert_eq!(refused.shrink, "weights");
    }
}
