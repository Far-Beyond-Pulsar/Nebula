//! The page and its data, over HTTP, to this machine only. It answers `GET` and
//! nothing else, and only to a `Host` that names this machine, so that a page
//! of another site cannot read it through a name it points here.

use std::sync::Arc;
use std::time::Duration;

use nebula_client::Client;
use nebula_proto::BuildId;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

use crate::collect::{lock, now_ns, output, Shared, MAX_BUILDS, MAX_JOBS};

const HEAD_BYTES: usize = 8 << 10;
const PATIENCE: Duration = Duration::from_secs(5);
const POLICY: &str = "default-src 'none'; script-src 'self'; \
    style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; \
    font-src https://fonts.gstatic.com; connect-src 'self'; img-src 'self' data:";

#[derive(Clone)]
pub struct Site {
    pub state: Shared,
    pub port: u16,
    /// Names this run, so that a page left open notices a restart.
    pub epoch: u64,
}

impl Site {
    /// Everything that changed after `since`.
    fn state_json(&self, since: u64) -> String {
        let state = lock(&self.state);
        json!({
            "epoch": self.epoch,
            "rev": state.rev,
            "now_ns": now_ns(),
            "limits": { "jobs": MAX_JOBS, "builds": MAX_BUILDS },
            "lost": state.lost,
            "status": state.status,
            "set": state.set,
            "builds": state.builds.values().filter(|b| b.rev > since).collect::<Vec<_>>(),
            "jobs": state.jobs.values().filter(|j| j.rev > since).collect::<Vec<_>>(),
            "compiles": state.compiles.iter().filter(|c| c.seq > since).collect::<Vec<_>>(),
        })
        .to_string()
    }

    /// The status, kind and body that answer the request `head`.
    pub fn answer(&self, head: &str) -> (&'static str, &'static str, String) {
        let plain = "text/plain; charset=utf-8";
        let mut lines = head.split("\r\n");
        let mut first = lines.next().unwrap_or_default().split(' ');
        let (method, target) = (first.next(), first.next().unwrap_or_default());
        let host = lines
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("host"))
            .map(|(_, value)| value.trim());
        let here = ["127.0.0.1", "localhost"]
            .iter()
            .any(|name| host == Some(format!("{name}:{}", self.port).as_str()));
        if !here {
            return ("403 Forbidden", plain, "not this machine's name".into());
        }
        if method != Some("GET") {
            return ("405 Method Not Allowed", plain, "only GET".into());
        }
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        match path {
            "/" => (
                "200 OK",
                "text/html; charset=utf-8",
                include_str!("../web/index.html").into(),
            ),
            "/style.css" => (
                "200 OK",
                "text/css; charset=utf-8",
                include_str!("../web/style.css").into(),
            ),
            "/data.js" => (
                "200 OK",
                "text/javascript; charset=utf-8",
                include_str!("../web/data.js").into(),
            ),
            "/lanes.js" => (
                "200 OK",
                "text/javascript; charset=utf-8",
                include_str!("../web/lanes.js").into(),
            ),
            "/app.js" => (
                "200 OK",
                "text/javascript; charset=utf-8",
                include_str!("../web/app.js").into(),
            ),
            "/state" => {
                let since = query
                    .strip_prefix("since=")
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(0);
                ("200 OK", "application/json", self.state_json(since))
            }
            _ => ("404 Not Found", plain, "no such page".into()),
        }
    }

    /// The answer to a request for a build's output, which asks the cluster.
    async fn log_of(&self, client: &Client, head: &str) -> Option<String> {
        let target = head.split("\r\n").next()?.split(' ').nth(1)?;
        let id = target.strip_prefix("/log?build=")?.parse().ok()?;
        match output(client, BuildId(id)).await {
            Ok(lines) => Some(json!({ "lines": lines }).to_string()),
            Err(why) => Some(json!({ "lines": [], "error": why }).to_string()),
        }
    }

    async fn serve_one(&self, client: &Client, mut stream: TcpStream) -> std::io::Result<()> {
        let mut head = Vec::new();
        let mut chunk = [0; 1024];
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            let read = stream.read(&mut chunk).await?;
            if read == 0 || head.len() + read > HEAD_BYTES {
                return Ok(());
            }
            head.extend_from_slice(&chunk[..read]);
        }
        let head = String::from_utf8_lossy(&head);
        let (mut status, mut kind, mut body) = self.answer(&head);
        // Only a request that passed the checks reaches the cluster.
        if status == "404 Not Found" {
            if let Some(log) = self.log_of(client, &head).await {
                (status, kind, body) = ("200 OK", "application/json", log);
            }
        }
        let header = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
             Content-Security-Policy: {POLICY}\r\nX-Content-Type-Options: nosniff\r\n\
             Referrer-Policy: no-referrer\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).await?;
        stream.write_all(body.as_bytes()).await?;
        stream.shutdown().await
    }

    pub async fn serve(self, client: Arc<Client>, listener: TcpListener) {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            };
            let (site, client) = (self.clone(), client.clone());
            tokio::spawn(async move {
                let _ = timeout(PATIENCE, site.serve_one(&client, stream)).await;
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site() -> Site {
        Site {
            state: Shared::default(),
            port: 7480,
            epoch: 1,
        }
    }

    #[test]
    fn only_this_machines_names_and_only_get_are_answered() {
        let ask = |method: &str, path: &str, host: &str| {
            let head = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\n\r\n");
            site().answer(&head).0
        };
        assert_eq!(ask("GET", "/", "127.0.0.1:7480"), "200 OK");
        assert_eq!(ask("GET", "/state?since=3", "localhost:7480"), "200 OK");
        assert_eq!(ask("GET", "/", "evil.example:7480"), "403 Forbidden");
        assert_eq!(ask("GET", "/", "127.0.0.1:9"), "403 Forbidden");
        assert_eq!(
            ask("POST", "/state", "localhost:7480"),
            "405 Method Not Allowed"
        );
        assert_eq!(ask("GET", "/../x", "localhost:7480"), "404 Not Found");
    }
}
