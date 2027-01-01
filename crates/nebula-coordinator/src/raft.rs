//! The types the Raft group is made of.

use std::io::Cursor;

use openraft::BasicNode;

use crate::state::{Applied, Command};

openraft::declare_raft_types!(
    pub Types:
        D = Command,
        R = Applied,
        NodeId = u64,
        Node = BasicNode,
        SnapshotData = Cursor<Vec<u8>>,
);

pub type Raft = openraft::Raft<Types>;
