//! What the agent knows of the machine it is on.

use std::process::Command;

use sysinfo::System;

/// The memory the machine has and how much of it is free, in bytes.
pub(crate) fn memory() -> (u64, u64) {
    let mut system = System::new();
    system.refresh_memory();
    (system.total_memory(), system.available_memory())
}

pub(crate) fn host_name() -> String {
    System::host_name().unwrap_or_else(|| "localhost".into())
}

/// The toolchains found on this machine, as "rustc 1.99.1".
pub fn toolchains() -> Vec<String> {
    let rustc = Command::new("rustc").arg("--version").output();
    rustc
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| {
            let text = String::from_utf8_lossy(&output.stdout);
            let mut words = text.split_whitespace();
            Some(format!("{} {}", words.next()?, words.next()?))
        })
        .into_iter()
        .collect()
}

/// Make `command` run below the priority of what else the machine does.
/// A [`crate::Builtin`] that starts programs of its own should use this.
pub fn low_priority(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `nice` is async-signal-safe and touches no memory.
        unsafe {
            command.pre_exec(|| {
                libc::nice(10);
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
        command.creation_flags(BELOW_NORMAL_PRIORITY_CLASS);
    }
}

/// Lower the priority of the calling thread, where a thread has its own.
pub(crate) fn low_thread_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: `nice` touches no memory; on Linux it applies to one thread.
    unsafe {
        libc::nice(10);
    }
}
