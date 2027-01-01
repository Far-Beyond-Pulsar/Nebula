//! What coordinators say to each other, inside `Request::Peer` and
//! `Response::Peer`: the Raft calls and the copy of events.

// The error type of a Raft call is openraft's, which its traits require.
#![allow(clippy::result_large_err)]

use std::time::Duration;

use nebula_net::{Cluster, Conn, Key};
use nebula_proto::wire::{Request, Response, Role};
use openraft::error::{
    InstallSnapshotError, NetworkError, PayloadTooLarge, RPCError, RaftError, RemoteError,
    Unreachable,
};
use openraft::network::{RPCOption, RaftNetwork, RaftNetworkFactory};
use openraft::raft::{
    AppendEntriesRequest, AppendEntriesResponse, InstallSnapshotRequest, InstallSnapshotResponse,
    VoteRequest, VoteResponse,
};
use openraft::BasicNode;
use serde::{Deserialize, Serialize};

use crate::cells::{CellReply, CellRequest};
use crate::codec::{decode, encode};
use crate::events::BuildEvents;
use crate::raft::Types;

/// An append larger than this is sent as fewer entries.
const APPEND_BYTES: usize = 16 << 20;

#[derive(Serialize, Deserialize)]
pub enum PeerRequest {
    Append(AppendEntriesRequest<Types>),
    Vote(VoteRequest<u64>),
    Snapshot(InstallSnapshotRequest<Types>),
    /// Part of the events, from the leader of `term`.
    /// `boot` is what the follower last answered, if the batch follows on what
    /// it was sent before.
    Events {
        term: u64,
        boot: Option<u64>,
        builds: Vec<BuildEvents>,
    },
    /// What a cell and the root, or two cells, say to each other.
    Cell(CellRequest),
}

#[derive(Serialize, Deserialize)]
pub enum PeerReply {
    Append(Result<AppendEntriesResponse<u64>, RaftError<u64>>),
    Vote(Result<VoteResponse<u64>, RaftError<u64>>),
    Snapshot(Result<InstallSnapshotResponse<u64>, RaftError<u64, InstallSnapshotError>>),
    /// `boot` changes when the follower restarts, and lost what it held.
    Events {
        boot: u64,
        taken: bool,
    },
    Cell(CellReply),
}

/// A connection to one other coordinator, made when needed.
pub struct Peer {
    id: u64,
    addr: String,
    key: Key,
    conn: Option<Conn>,
}

pub enum PeerError {
    Unreachable(nebula_net::Error),
    Broken(std::io::Error),
}

impl Peer {
    pub fn new(id: u64, addr: String, key: Key) -> Self {
        Self {
            id,
            addr,
            key,
            conn: None,
        }
    }

    /// Send already encoded bytes. The connection is kept only after a whole
    /// exchange, so dropping this future half way is safe.
    pub async fn send(&mut self, bytes: Vec<u8>) -> Result<PeerReply, PeerError> {
        let mut conn = match self.conn.take() {
            Some(conn) => conn,
            None => Conn::connect(&self.addr, Role::Peer, &self.key)
                .await
                .map_err(PeerError::Unreachable)?,
        };
        let response = Cluster::exchange(&mut conn, &Request::Peer(bytes))
            .await
            .map_err(|e| PeerError::Broken(std::io::Error::other(e)))?;
        let Response::Peer(bytes) = response else {
            return Err(PeerError::Broken(std::io::Error::other(
                "not a peer answer",
            )));
        };
        let reply = decode(&bytes).map_err(PeerError::Broken)?;
        self.conn = Some(conn);
        Ok(reply)
    }

    async fn call<E: std::error::Error>(
        &mut self,
        bytes: Vec<u8>,
        option: RPCOption,
    ) -> Result<PeerReply, RPCError<u64, BasicNode, E>> {
        let sent = tokio::time::timeout(
            option.hard_ttl().max(Duration::from_millis(1)),
            self.send(bytes),
        );
        match sent.await {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(PeerError::Unreachable(e))) => Err(Unreachable::new(&e).into()),
            Ok(Err(PeerError::Broken(e))) => Err(NetworkError::new(&e).into()),
            Err(e) => Err(NetworkError::new(&e).into()),
        }
    }

    fn answer<T, E: std::error::Error>(
        &self,
        reply: Result<T, E>,
    ) -> Result<T, RPCError<u64, BasicNode, E>> {
        reply.map_err(|e| RemoteError::new(self.id, e).into())
    }
}

fn wrong_answer<E: std::error::Error>() -> RPCError<u64, BasicNode, E> {
    NetworkError::new(&std::io::Error::other("wrong kind of answer")).into()
}

/// Makes the connections Raft uses.
pub struct Network {
    pub key: Key,
}

impl RaftNetworkFactory<Types> for Network {
    type Network = Peer;

    async fn new_client(&mut self, target: u64, node: &BasicNode) -> Peer {
        Peer::new(target, node.addr.clone(), self.key.clone())
    }
}

impl RaftNetwork<Types> for Peer {
    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<Types>,
        option: RPCOption,
    ) -> Result<AppendEntriesResponse<u64>, RPCError<u64, BasicNode, RaftError<u64>>> {
        let entries = rpc.entries.len() as u64;
        let bytes = encode(&PeerRequest::Append(rpc));
        if bytes.len() > APPEND_BYTES && entries > 1 {
            return Err(PayloadTooLarge::new_entries_hint(entries / 2).into());
        }
        match self.call(bytes, option).await? {
            PeerReply::Append(reply) => self.answer(reply),
            _ => Err(wrong_answer()),
        }
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<u64>,
        option: RPCOption,
    ) -> Result<VoteResponse<u64>, RPCError<u64, BasicNode, RaftError<u64>>> {
        match self.call(encode(&PeerRequest::Vote(rpc)), option).await? {
            PeerReply::Vote(reply) => self.answer(reply),
            _ => Err(wrong_answer()),
        }
    }

    async fn install_snapshot(
        &mut self,
        rpc: InstallSnapshotRequest<Types>,
        option: RPCOption,
    ) -> Result<
        InstallSnapshotResponse<u64>,
        RPCError<u64, BasicNode, RaftError<u64, InstallSnapshotError>>,
    > {
        match self
            .call(encode(&PeerRequest::Snapshot(rpc)), option)
            .await?
        {
            PeerReply::Snapshot(reply) => self.answer(reply),
            _ => Err(wrong_answer()),
        }
    }
}
