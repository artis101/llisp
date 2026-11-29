//! A read-only mapping of a whole file. The model file is larger than half
//! the device's memory, so it is never read into a buffer: the kernel pages
//! the expert weights in as tokens touch them and may drop them again.

use std::{fs::File, io, ops::Deref, os::fd::AsRawFd, ptr::NonNull};

use std::ffi::{c_int, c_void};

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    #[cfg(target_os = "linux")]
    fn sysconf(name: c_int) -> std::ffi::c_long;
}

/// The bytes of a file, mapped read-only for as long as this lives.
#[derive(Debug)]
pub struct Mmap {
    at: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is read-only and private; nothing writes through it.
unsafe impl Send for Mmap {}
// SAFETY: as above; shared reads of immutable memory.
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(file: &File) -> io::Result<Mmap> {
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("the file does not fit in the address space"))?;
        if len == 0 {
            return Err(io::Error::other("the file is empty"));
        }
        // SAFETY: a fresh private read-only mapping of an open file; the
        // result is checked before use.
        let at = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if at as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        let at = NonNull::new(at.cast::<u8>()).ok_or_else(|| io::Error::other("mmap gave null"))?;
        Ok(Mmap { at, len })
    }
}

#[cfg(target_os = "linux")]
impl Mmap {
    /// Lets go of the pages that lie wholly inside `start..start + len`,
    /// for bytes that have been copied elsewhere: a later read pages them
    /// in from the file again.
    pub fn release(&self, start: usize, len: usize) {
        const MADV_DONTNEED: c_int = 4;
        const SC_PAGESIZE: c_int = 30;
        // SAFETY: a query with no memory involved.
        let page = usize::try_from(unsafe { sysconf(SC_PAGESIZE) })
            .unwrap_or(4096)
            .max(1);
        let end = (start + len).min(self.len) / page * page;
        let first = start.next_multiple_of(page);
        if first < end {
            // SAFETY: whole pages inside this read-only file mapping; what
            // is dropped is read from the file again when it is touched.
            unsafe {
                madvise(
                    self.at.as_ptr().add(first).cast(),
                    end - first,
                    MADV_DONTNEED,
                );
            }
        }
    }
}

impl Deref for Mmap {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `at..at+len` is a live read-only mapping until drop.
        unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `open`, unmapped once.
        unsafe {
            munmap(self.at.as_ptr().cast(), self.len);
        }
    }
}
