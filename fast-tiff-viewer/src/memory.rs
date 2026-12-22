/// Available physical memory in bytes on Windows and Linux, when reported.
pub fn available_memory() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: `GlobalMemoryStatusEx` fills a `MEMORYSTATUSEX` whose
        // `dwLength` says how big it is, which is the whole of the contract.
        // The struct is plain data and lives on this stack for the call.
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) != 0 {
                return Some(status.ullAvailPhys);
            }
        }
        None
    }
    // `MemAvailable` rather than `MemFree`: the kernel's own estimate of what a
    // new process could get, which counts reclaimable cache. `MemFree` on a
    // machine that has been up a while reads as almost nothing.
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib.saturating_mul(1024))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}
