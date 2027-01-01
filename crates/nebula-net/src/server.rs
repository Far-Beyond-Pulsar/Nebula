use std::future::Future;
use std::sync::Arc;

use nebula_proto::wire::{Request, Response, Role};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::{Conn, Keys};

/// The most connections one listener serves at once.
const MAX_CONNECTIONS: usize = 4096;

/// Answers requests.
pub trait Handler: Send + Sync + 'static {
    fn handle(&self, role: Role, request: Request) -> impl Future<Output = Response> + Send;
}

/// Serve `listener` until the future is dropped, which closes every
/// connection. A request its role may not send is answered
/// [`Response::Denied`] without reaching `handler`.
pub async fn serve(listener: TcpListener, keys: Keys, handler: Arc<impl Handler>) {
    let keys = Arc::new(keys);
    let limit = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let mut tasks = JoinSet::new();
    loop {
        while tasks.try_join_next().is_some() {}
        let Ok(permit) = limit.clone().acquire_owned().await else {
            return;
        };
        let stream = match listener.accept().await {
            Ok((stream, _)) => stream,
            Err(_) => {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            }
        };
        let keys = keys.clone();
        let handler = handler.clone();
        tasks.spawn(async move {
            let _permit = permit;
            let Ok((mut conn, role)) = Conn::accept(stream, &keys).await else {
                return;
            };
            while let Ok(request) = conn.recv::<Request>().await {
                let response = if role.may(&request) {
                    handler.handle(role, request).await
                } else {
                    Response::Denied
                };
                if conn.send(&response).await.is_err() {
                    return;
                }
            }
        });
    }
}
