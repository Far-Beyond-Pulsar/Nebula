//! How busy the machine is, measured on a thread of its own so that a slow
//! answer from a graphics driver does not delay heartbeats.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_proto::wire::{GpuLoad, MachineLoad};
use sysinfo::{Disks, Networks, System};

use crate::lock;

const EVERY: Duration = Duration::from_secs(1);

/// Measure until the last holder of the answer is gone.
pub(crate) fn watch(data_dir: &Path) -> Arc<Mutex<MachineLoad>> {
    let shared = Arc::new(Mutex::new(MachineLoad::default()));
    let weak = Arc::downgrade(&shared);
    let data_dir = data_dir.to_path_buf();
    // Without the thread the load stays empty, which is what is known of it.
    let _ = std::thread::Builder::new()
        .name("machine-load".into())
        .spawn(move || {
            let mut sampler = Sampler::new(data_dir);
            loop {
                std::thread::sleep(EVERY);
                let load = sampler.sample();
                match weak.upgrade() {
                    Some(shared) => *lock(&shared) = load,
                    None => return,
                }
            }
        });
    shared
}

struct Sampler {
    system: System,
    disks: Disks,
    networks: Networks,
    data_dir: PathBuf,
    last: Instant,
    nvidia: bool,
}

impl Sampler {
    fn new(data_dir: PathBuf) -> Self {
        let mut system = System::new();
        // Use is counted between two looks, so the first only starts it.
        system.refresh_cpu_usage();
        Self {
            system,
            disks: Disks::new_with_refreshed_list(),
            networks: Networks::new_with_refreshed_list(),
            data_dir: std::path::absolute(&data_dir).unwrap_or(data_dir),
            last: Instant::now(),
            nvidia: true,
        }
    }

    fn sample(&mut self) -> MachineLoad {
        self.system.refresh_cpu_usage();
        self.disks.refresh(true);
        self.networks.refresh(true);
        let seconds = self.last.elapsed().as_secs_f64().max(0.001);
        self.last = Instant::now();
        let rate = |bytes: u64| (bytes as f64 / seconds) as u64;

        let core_percent = self
            .system
            .cpus()
            .iter()
            .map(|cpu| cpu.cpu_usage().round().clamp(0.0, 100.0) as u8)
            .collect();
        // The disk mounted closest above the data folder.
        let home = self
            .disks
            .iter()
            .filter(|disk| self.data_dir.starts_with(disk.mount_point()))
            .max_by_key(|disk| disk.mount_point().as_os_str().len());
        let (disk_total_bytes, disk_free_bytes) =
            home.map_or((0, 0), |d| (d.total_space(), d.available_space()));
        // A disk mounted twice is listed twice.
        let mut seen = std::collections::BTreeSet::new();
        let (read, written) = self
            .disks
            .iter()
            .filter(|disk| seen.insert(disk.name().to_owned()))
            .map(|disk| disk.usage())
            .fold((0, 0), |(r, w), u| (r + u.read_bytes, w + u.written_bytes));
        let (received, sent) = self
            .networks
            .iter()
            .filter(|(name, _)| !name.starts_with("lo") && !name.starts_with("Loopback"))
            .fold((0, 0), |(r, s), (_, n)| {
                (r + n.received(), s + n.transmitted())
            });
        MachineLoad {
            core_percent,
            disk_total_bytes,
            disk_free_bytes,
            disk_read_rate: rate(read),
            disk_write_rate: rate(written),
            net_receive_rate: rate(received),
            net_send_rate: rate(sent),
            gpus: self.gpus(),
        }
    }

    /// NVIDIA's cards through its own tool, else what Linux tells of others.
    fn gpus(&mut self) -> Vec<GpuLoad> {
        if self.nvidia {
            let mut command = Command::new("nvidia-smi");
            command.args([
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ]);
            crate::low_priority(&mut command);
            match command.output() {
                Ok(out) if out.status.success() => {
                    return nvidia(&String::from_utf8_lossy(&out.stdout))
                }
                // A machine without it is not asked again.
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => self.nvidia = false,
                _ => {}
            }
        }
        sysfs(Path::new("/sys/class/drm"))
    }
}

/// `name, busy, used MiB, total MiB`, a card to a line.
fn nvidia(text: &str) -> Vec<GpuLoad> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let name = fields.next().filter(|n| !n.is_empty())?.to_owned();
            let mut number = || fields.next().and_then(|f| f.parse::<u64>().ok());
            Some(GpuLoad {
                name,
                busy_percent: number().map(|n| n.min(100) as u8),
                memory_used_bytes: number().map(|n| n << 20),
                memory_total_bytes: number().map(|n| n << 20),
            })
        })
        .collect()
}

fn sysfs(drm: &Path) -> Vec<GpuLoad> {
    let Ok(cards) = std::fs::read_dir(drm) else {
        return Vec::new();
    };
    let mut cards: Vec<PathBuf> = cards.flatten().map(|c| c.path()).collect();
    cards.sort();
    cards
        .into_iter()
        .filter_map(|card| {
            let number = |file: &str| -> Option<u64> {
                std::fs::read_to_string(card.join("device").join(file))
                    .ok()?
                    .trim()
                    .parse()
                    .ok()
            };
            let busy = number("gpu_busy_percent")?;
            Some(GpuLoad {
                name: card.file_name()?.to_string_lossy().into_owned(),
                busy_percent: Some(busy.min(100) as u8),
                memory_used_bytes: number("mem_info_vram_used"),
                memory_total_bytes: number("mem_info_vram_total"),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_lines_are_read_and_unknown_figures_left_out() {
        let cards = nvidia("RTX 3070, 41, 2048, 8192\nOld card, [N/A], [N/A], 1024\n");
        assert_eq!(cards[0].busy_percent, Some(41));
        assert_eq!(cards[0].memory_used_bytes, Some(2048 << 20));
        assert_eq!(
            (cards[1].busy_percent, cards[1].memory_used_bytes),
            (None, None)
        );
        assert_eq!(cards[1].memory_total_bytes, Some(1024 << 20));
    }

    #[test]
    fn this_machine_is_measured() {
        let mut sampler = Sampler::new(std::env::temp_dir());
        std::thread::sleep(Duration::from_millis(300));
        let load = sampler.sample();
        assert!(!load.core_percent.is_empty());
        assert!(load.disk_total_bytes >= load.disk_free_bytes);
    }
}
