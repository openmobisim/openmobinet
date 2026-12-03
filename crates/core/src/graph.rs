//! The graph the kernels search: nodes `0..n`, arcs with an upstream and a downstream node, and
//! for each node the arcs that leave it and the arcs that enter it.

use crate::{Error, Result};

/// A directed graph on plain arrays, built once and searched many times.
///
/// An arc is travelled from its upstream node to its downstream node. A node whose `through` is
/// false ends routes and starts them but no route passes through it.
#[derive(Debug)]
pub struct Graph {
    arc_from: Vec<u32>,
    arc_to: Vec<u32>,
    through: Vec<bool>,
    out_start: Vec<usize>,
    out_arcs: Vec<u32>,
    in_start: Vec<usize>,
    in_arcs: Vec<u32>,
}

impl Graph {
    /// Builds the graph from its arcs' ends and its nodes' `through` marks.
    ///
    /// # Errors
    /// When the two arc arrays differ in length, `through` does not have one mark per node, an
    /// arc names a node that does not exist, or there are more nodes or arcs than a `u32` counts.
    pub fn new(
        n_nodes: usize,
        arc_from: Vec<u32>,
        arc_to: Vec<u32>,
        through: Vec<bool>,
    ) -> Result<Self> {
        if arc_from.len() != arc_to.len() {
            return Err(Error::new(format!(
                "arc_from has {} arcs and arc_to has {}",
                arc_from.len(),
                arc_to.len()
            )));
        }
        if through.len() != n_nodes {
            return Err(Error::new(format!(
                "through has {} marks for {n_nodes} nodes",
                through.len()
            )));
        }
        // `u32::MAX` itself is kept free: the trees use it for "no arc".
        if u32::try_from(n_nodes).is_err() || u32::try_from(arc_from.len()).is_err() {
            return Err(Error::new("more nodes or arcs than the kernels can index".to_owned()));
        }
        for (name, ends) in [("arc_from", &arc_from), ("arc_to", &arc_to)] {
            if let Some(arc) = ends.iter().position(|&node| node as usize >= n_nodes) {
                return Err(Error::new(format!(
                    "{name}[{arc}] is node {}, and there are {n_nodes} nodes",
                    ends[arc]
                )));
            }
        }
        let (out_start, out_arcs) = arcs_by_node(n_nodes, &arc_from);
        let (in_start, in_arcs) = arcs_by_node(n_nodes, &arc_to);
        Ok(Self { arc_from, arc_to, through, out_start, out_arcs, in_start, in_arcs })
    }

    /// The number of nodes.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.through.len()
    }

    /// The number of arcs.
    #[must_use]
    pub fn n_arcs(&self) -> usize {
        self.arc_from.len()
    }

    /// The upstream node of an arc.
    #[must_use]
    pub fn from(&self, arc: u32) -> u32 {
        self.arc_from[arc as usize]
    }

    /// The downstream node of an arc.
    #[must_use]
    pub fn to(&self, arc: u32) -> u32 {
        self.arc_to[arc as usize]
    }

    /// Whether routes may pass through a node.
    #[must_use]
    pub fn through(&self, node: u32) -> bool {
        self.through[node as usize]
    }

    /// The arcs that leave a node, in arc order.
    #[must_use]
    pub fn out_arcs(&self, node: u32) -> &[u32] {
        let node = node as usize;
        &self.out_arcs[self.out_start[node]..self.out_start[node + 1]]
    }

    /// The arcs that enter a node, in arc order.
    #[must_use]
    pub fn in_arcs(&self, node: u32) -> &[u32] {
        let node = node as usize;
        &self.in_arcs[self.in_start[node]..self.in_start[node + 1]]
    }
}

/// The arcs grouped by one of their ends: for node `i` the arcs `arcs[start[i]..start[i + 1]]`,
/// in arc order.
fn arcs_by_node(n_nodes: usize, ends: &[u32]) -> (Vec<usize>, Vec<u32>) {
    let mut start = vec![0usize; n_nodes + 1];
    for &node in ends {
        start[node as usize + 1] += 1;
    }
    for node in 0..n_nodes {
        start[node + 1] += start[node];
    }
    let mut next = start.clone();
    let mut arcs = vec![0u32; ends.len()];
    for (arc, &node) in (0u32..).zip(ends) {
        arcs[next[node as usize]] = arc;
        next[node as usize] += 1;
    }
    (start, arcs)
}

#[cfg(test)]
mod tests {
    use super::Graph;

    #[test]
    fn each_node_lists_its_arcs_in_arc_order() {
        // Arcs: 0: 0->1, 1: 0->2, 2: 1->2, 3: 2->0, 4: 0->1 (a second arc beside arc 0).
        let graph = Graph::new(3, vec![0, 0, 1, 2, 0], vec![1, 2, 2, 0, 1], vec![true; 3]).unwrap();
        assert_eq!(graph.out_arcs(0), [0, 1, 4]);
        assert_eq!(graph.out_arcs(1), [2]);
        assert_eq!(graph.out_arcs(2), [3]);
        assert_eq!(graph.in_arcs(0), [3]);
        assert_eq!(graph.in_arcs(1), [0, 4]);
        assert_eq!(graph.in_arcs(2), [1, 2]);
    }

    #[test]
    fn an_arc_to_a_node_that_does_not_exist_is_refused() {
        assert!(Graph::new(2, vec![0], vec![2], vec![true; 2]).is_err());
    }

    #[test]
    fn arrays_of_the_wrong_length_are_refused() {
        assert!(Graph::new(2, vec![0, 1], vec![1], vec![true; 2]).is_err());
        assert!(Graph::new(2, vec![0], vec![1], vec![true; 3]).is_err());
    }
}
