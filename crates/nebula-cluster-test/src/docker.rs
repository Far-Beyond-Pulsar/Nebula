//! The machines of the cluster, which are containers of this compose project.
//! Everything is done with the `docker` command over the mounted socket.

use std::process::Stdio;

use tokio::process::Command;

use crate::Result;

async fn docker(args: &[&str]) -> Result<String> {
    let out = Command::new("docker")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .await?;
    if !out.status.success() {
        return Err(format!(
            "docker {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

pub struct Docker {
    project: String,
    network: String,
}

impl Docker {
    /// Find the project and network this container is part of.
    pub async fn open() -> Result<Self> {
        let me = std::fs::read_to_string("/etc/hostname")?;
        let project = docker(&[
            "inspect",
            "--format",
            "{{index .Config.Labels \"com.docker.compose.project\"}}",
            me.trim(),
        ])
        .await?;
        if project.is_empty() {
            return Err("this container is not part of a compose project".into());
        }
        Ok(Self {
            network: format!("{project}_default"),
            project,
        })
    }

    async fn id(&self, service: &str) -> Result<String> {
        let project = format!("label=com.docker.compose.project={}", self.project);
        let named = format!("label=com.docker.compose.service={service}");
        let id = docker(&["ps", "-aq", "--filter", &project, "--filter", &named]).await?;
        match id.lines().next() {
            Some(id) => Ok(id.to_owned()),
            None => Err(format!("there is no container for {service}").into()),
        }
    }

    /// End a machine at once, as a power cut would.
    pub async fn kill(&self, service: &str) -> Result<()> {
        println!("      kill {service}");
        docker(&["kill", &self.id(service).await?]).await?;
        Ok(())
    }

    /// Start a machine again, leaving its network as it is.
    pub async fn start(&self, service: &str) -> Result<()> {
        println!("      start {service}");
        docker(&["start", &self.id(service).await?]).await?;
        Ok(())
    }

    /// Cut a machine off from every other.
    pub async fn disconnect(&self, service: &str) -> Result<()> {
        println!("      disconnect {service}");
        docker(&[
            "network",
            "disconnect",
            &self.network,
            &self.id(service).await?,
        ])
        .await?;
        Ok(())
    }

    async fn connected(&self, id: &str) -> Result<bool> {
        let networks = docker(&[
            "inspect",
            "--format",
            "{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}",
            id,
        ])
        .await?;
        Ok(networks.split_whitespace().any(|n| n == self.network))
    }

    pub async fn running(&self, service: &str) -> Result<bool> {
        let id = self.id(service).await?;
        Ok(docker(&["inspect", "--format", "{{.State.Running}}", &id]).await? == "true")
    }

    /// Connect and start a machine, whatever was done to it.
    pub async fn restore(&self, service: &str) -> Result<()> {
        let id = self.id(service).await?;
        if !self.connected(&id).await? {
            println!("      reconnect {service}");
            docker(&["network", "connect", "--alias", service, &self.network, &id]).await?;
        }
        if !self.running(service).await? {
            println!("      start {service}");
            docker(&["start", &id]).await?;
        }
        Ok(())
    }

    /// The last lines a machine logged.
    pub async fn logs(&self, service: &str, lines: u32) -> Result<String> {
        let id = self.id(service).await?;
        let out = Command::new("docker")
            .args(["logs", "--tail", &lines.to_string(), &id])
            .output()
            .await?;
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        Ok(text)
    }
}
