//! The page and its data, over HTTP. It answers `GET` and nothing else.
//!
//! A request from this machine that names this machine (its `Host`) is answered
//! as it is, so that a page of another site cannot read it through a name it
//! points here. Any other needs the view key (`NEBULA_VIEW_KEY`), and without
//! one is refused. The view key reads the page and nothing more: the submit key
//! never leaves this program.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use nebula_client::Client;
use nebula_proto::BuildId;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::OnceCell;
use tokio::time::timeout;

use crate::collect::{lock, now_ns, output, Shared, MAX_BUILDS, MAX_JOBS};

const HEAD_BYTES: usize = 8 << 10;
const PATIENCE: Duration = Duration::from_secs(5);
const POLICY: &str = "default-src 'none'; script-src 'self'; \
    style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; \
    font-src https://fonts.gstatic.com; connect-src 'self'; img-src 'self' data:";

/// Who may read the page.
#[derive(Clone, Debug, Default)]
pub struct Access {
    /// The key that lets another machine read the page.
    pub view_key: Option<String>,
    /// Every connection comes through a port that is published on this
    /// machine's 127.0.0.1 only, as into a container.
    pub published_locally: bool,
}

#[derive(Clone)]
pub struct Site {
    pub state: Shared,
    /// The client for a build's output, once the cluster answers.
    pub client: Arc<OnceCell<Arc<Client>>>,
    /// Names this run, so that a page left open notices a restart.
    pub epoch: u64,
    pub access: Access,
}

/// One answer: its status, headers of its own, kind and body.
pub struct Answer {
    pub status: &'static str,
    pub headers: String,
    pub kind: &'static str,
    pub body: String,
}

const PLAIN: &str = "text/plain; charset=utf-8";
const HTML: &str = "text/html; charset=utf-8";
const SCRIPT: &str = "text/javascript; charset=utf-8";
const COOKIE: &str = "nebula_view";
const SIGN_IN: &str = "<!DOCTYPE html><html lang=\"en\"><meta charset=\"utf-8\">\
    <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Pulsar build cluster</title>\
    <body style=\"margin:0;height:100vh;display:grid;place-items:center;background:#0a0a0a;color:#fafafa;font:14px system-ui\">\
    <form method=\"get\" action=\"/\"><label>View key <input type=\"password\" name=\"key\" autofocus></label> \
    <button>Watch</button></form>";

fn plain(status: &'static str, body: impl Into<String>) -> Answer {
    Answer {
        status,
        headers: String::new(),
        kind: PLAIN,
        body: body.into(),
    }
}

fn ok(kind: &'static str, body: impl Into<String>) -> Answer {
    Answer {
        status: "200 OK",
        headers: String::new(),
        kind,
        body: body.into(),
    }
}

/// Whether `host` (a `Host` header) names this machine, at whatever port.
fn names_this_machine(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    ["127.0.0.1", "localhost", "[::1]"]
        .iter()
        .any(|local| name.eq_ignore_ascii_case(local))
}

/// A value of a query or a cookie as it was before it was written into one.
fn unescape(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| text.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Compare without telling by the time taken how much of a guess was right.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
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

    /// The answer to the request `head` from `peer`.
    pub fn answer(&self, head: &str, peer: IpAddr) -> Answer {
        let mut lines = head.split("\r\n");
        let mut first = lines.next().unwrap_or_default().split(' ');
        let (method, target) = (first.next(), first.next().unwrap_or_default());
        let headers: Vec<(&str, &str)> = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim(), value.trim()))
            .collect();
        let header = |wanted: &str| {
            headers
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(wanted))
                .map(|(_, value)| *value)
        };
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let open = header("host").is_some_and(names_this_machine)
            && (peer.to_canonical().is_loopback() || self.access.published_locally);
        if !open {
            let Some(key) = &self.access.view_key else {
                return plain(
                    "403 Forbidden",
                    "This dashboard is open to this machine only, by 127.0.0.1 or localhost. \
                     To watch from elsewhere, give it a view key (NEBULA_VIEW_KEY).",
                );
            };
            let given = query
                .split('&')
                .find_map(|pair| pair.strip_prefix("key="))
                .map(unescape);
            let kept = header("cookie").and_then(|cookies| {
                cookies
                    .split(';')
                    .filter_map(|c| c.trim().split_once('='))
                    .find(|(name, _)| *name == COOKIE)
                    .map(|(_, value)| unescape(value))
            });
            if given.as_deref().is_some_and(|g| same(g, key)) {
                if path == "/" && method == Some("GET") {
                    return Answer {
                        status: "303 See Other",
                        // The key then leaves the address bar.
                        headers: format!(
                            "Location: /\r\nSet-Cookie: {COOKIE}={key}; HttpOnly; SameSite=Strict; Path=/\r\n"
                        ),
                        kind: PLAIN,
                        body: String::new(),
                    };
                }
            } else if !kept.is_some_and(|k| same(&k, key)) {
                return Answer {
                    status: "401 Unauthorized",
                    headers: String::new(),
                    kind: HTML,
                    body: SIGN_IN.into(),
                };
            }
        }
        if method != Some("GET") {
            return plain("405 Method Not Allowed", "only GET");
        }
        match path {
            "/" => ok(HTML, include_str!("../web/index.html")),
            "/style.css" => ok("text/css; charset=utf-8", include_str!("../web/style.css")),
            "/data.js" => ok(SCRIPT, include_str!("../web/data.js")),
            "/lanes.js" => ok(SCRIPT, include_str!("../web/lanes.js")),
            "/app.js" => ok(SCRIPT, include_str!("../web/app.js")),
            "/state" => {
                let since = query
                    .strip_prefix("since=")
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(0);
                ok("application/json", self.state_json(since))
            }
            _ => plain("404 Not Found", "no such page"),
        }
    }

    /// The answer to a request for a build's output, which asks the cluster.
    async fn log_of(&self, head: &str) -> Option<String> {
        let target = head.split("\r\n").next()?.split(' ').nth(1)?;
        let id = target.strip_prefix("/log?build=")?.split('&').next()?;
        let id = id.parse().ok()?;
        let lines = match self.client.get() {
            Some(client) => output(client, BuildId(id)).await,
            None => Err("no contact with the cluster yet".into()),
        };
        Some(match lines {
            Ok(lines) => json!({ "lines": lines }).to_string(),
            Err(why) => json!({ "lines": [], "error": why }).to_string(),
        })
    }

    async fn serve_one(&self, peer: IpAddr, mut stream: TcpStream) -> std::io::Result<()> {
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
        let mut answer = self.answer(&head, peer);
        // Only a request that passed the checks reaches the cluster.
        if answer.status == "404 Not Found" {
            if let Some(log) = self.log_of(&head).await {
                answer = ok("application/json", log);
            }
        }
        let Answer {
            status,
            headers,
            kind,
            body,
        } = answer;
        let header = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n{headers}\
             Content-Security-Policy: {POLICY}\r\nX-Content-Type-Options: nosniff\r\n\
             Referrer-Policy: no-referrer\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).await?;
        stream.write_all(body.as_bytes()).await?;
        stream.shutdown().await
    }

    pub async fn serve(self, listener: TcpListener) {
        loop {
            let Ok((stream, peer)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            };
            let site = self.clone();
            tokio::spawn(async move {
                let _ = timeout(PATIENCE, site.serve_one(peer.ip(), stream)).await;
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL: IpAddr = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
    const LAN: IpAddr = IpAddr::V4(std::net::Ipv4Addr::new(192, 168, 1, 20));

    fn site(access: Access) -> Site {
        Site {
            state: Shared::default(),
            client: Arc::default(),
            epoch: 1,
            access,
        }
    }

    fn ask(site: &Site, peer: IpAddr, method: &str, path: &str, host: &str) -> &'static str {
        let head = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\n\r\n");
        site.answer(&head, peer).status
    }

    #[test]
    fn only_this_machine_and_only_get_are_answered() {
        let site = site(Access::default());
        assert_eq!(ask(&site, LOCAL, "GET", "/", "127.0.0.1:7480"), "200 OK");
        assert_eq!(
            ask(&site, LOCAL, "GET", "/state?since=3", "localhost:9"),
            "200 OK"
        );
        assert_eq!(ask(&site, LOCAL, "GET", "/", "[::1]:7480"), "200 OK");
        // A name another site points here.
        assert_eq!(
            ask(&site, LOCAL, "GET", "/", "evil.example:7480"),
            "403 Forbidden"
        );
        // Another machine, whatever it calls this one.
        assert_eq!(
            ask(&site, LAN, "GET", "/", "127.0.0.1:7480"),
            "403 Forbidden"
        );
        assert_eq!(
            ask(&site, LOCAL, "POST", "/state", "localhost:7480"),
            "405 Method Not Allowed"
        );
        assert_eq!(
            ask(&site, LOCAL, "GET", "/../x", "localhost:7480"),
            "404 Not Found"
        );
    }

    #[test]
    fn a_container_trusts_its_published_port_for_local_names_only() {
        let site = site(Access {
            view_key: None,
            published_locally: true,
        });
        let gateway = IpAddr::V4(std::net::Ipv4Addr::new(172, 17, 0, 1));
        assert_eq!(ask(&site, gateway, "GET", "/", "127.0.0.1:7480"), "200 OK");
        assert_eq!(
            ask(&site, gateway, "GET", "/", "192.168.1.5:7480"),
            "403 Forbidden"
        );
    }

    #[test]
    fn another_machine_needs_the_view_key() {
        let site = site(Access {
            view_key: Some("s3cret".into()),
            published_locally: false,
        });
        assert_eq!(
            ask(&site, LAN, "GET", "/", "192.168.1.5:7480"),
            "401 Unauthorized"
        );
        assert_eq!(
            ask(&site, LAN, "GET", "/state?key=guess", "192.168.1.5:7480"),
            "401 Unauthorized"
        );
        assert_eq!(
            ask(&site, LAN, "GET", "/state?key=s3cret", "192.168.1.5:7480"),
            "200 OK"
        );
        let signed = site.answer(
            "GET /?key=s3cret HTTP/1.1\r\nHost: 192.168.1.5:7480\r\n\r\n",
            LAN,
        );
        assert_eq!(signed.status, "303 See Other");
        assert!(signed
            .headers
            .contains("Set-Cookie: nebula_view=s3cret; HttpOnly"));
        let head = "GET / HTTP/1.1\r\nHost: 192.168.1.5:7480\r\nCookie: nebula_view=s3cret\r\n\r\n";
        assert_eq!(site.answer(head, LAN).status, "200 OK");
    }
}
