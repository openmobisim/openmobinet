//! Shortest-path trees: from an origin to every node, or from every node to a destination, and what
//! is read from them: loaded arc flows, least costs, sums of other arc values along the shortest
//! routes, and the routes themselves.
//!
//! Every search is one tree per origin (or destination), which serves all its pairs. An arc of
//! infinite cost does not exist for the call. A node that routes may not pass through is labelled
//! like any node but its arcs are followed only when it is the tree's root.
//!
//! Ties: a node keeps the first label found, and the heap orders by (cost, node index), so a tree
//! is the same on every run. Roots are processed in blocks of [`BLOCK`] in index order; each block
//! is summed alone and the block sums are added in block order, so a result is the same bit for
//! bit at any number of threads.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::graph::Graph;
use crate::{Error, Result, map_blocks};

/// The number of roots in a block: fixed, so that sums do not depend on the number of threads.
pub const BLOCK: usize = 8;
/// The number of blocks whose arc flows are held at once while loading.
const WAVE: usize = 32;
/// The mark of a node that no arc of the tree leads to (the root, or a node not reached).
const NO_ARC: u32 = u32::MAX;

/// A node waiting in the heap with the cost it had when it was pushed.
#[derive(Clone, Copy)]
pub(crate) struct Label {
    pub(crate) cost: f64,
    pub(crate) node: u32,
}

impl Ord for Label {
    /// The smallest (cost, node index) is the greatest label: `BinaryHeap` pops the greatest.
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for Label {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Label {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Label {}

/// Which way a tree grows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    /// From the root along the arcs: least costs from the root to every node.
    Forward,
    /// To the root against the arcs: least costs from every node to the root.
    Backward,
}

/// One shortest-path tree and the memory it is grown in, reused from root to root.
pub(crate) struct Tree {
    /// The least cost between the root and each node; infinite where there is no route.
    pub(crate) cost: Vec<f64>,
    /// Forward: the last arc of the route to each node. Backward: the first arc of its route.
    arc: Vec<u32>,
    /// The nodes reached, in the order their costs became final; the root first.
    order: Vec<u32>,
    heap: BinaryHeap<Label>,
}

impl Tree {
    pub(crate) fn new(n_nodes: usize) -> Self {
        Self {
            cost: vec![f64::INFINITY; n_nodes],
            arc: vec![NO_ARC; n_nodes],
            order: Vec::with_capacity(n_nodes),
            heap: BinaryHeap::new(),
        }
    }

    /// Grows the tree of `root` (Dijkstra 1959).
    pub(crate) fn grow(&mut self, graph: &Graph, cost: &[f64], root: u32, direction: Direction) {
        self.cost.fill(f64::INFINITY);
        self.arc.fill(NO_ARC);
        self.order.clear();
        self.heap.clear();
        self.cost[root as usize] = 0.0;
        self.heap.push(Label { cost: 0.0, node: root });
        while let Some(label) = self.heap.pop() {
            let node = label.node;
            if label.cost > self.cost[node as usize] {
                continue; // an older, dearer label of a node since improved
            }
            self.order.push(node);
            if node != root && !graph.through(node) {
                continue; // routes end or start here, none passes through
            }
            let arcs = match direction {
                Direction::Forward => graph.out_arcs(node),
                Direction::Backward => graph.in_arcs(node),
            };
            for &arc in arcs {
                let arc_cost = cost[arc as usize];
                if arc_cost.is_infinite() {
                    continue; // this arc does not exist for this call
                }
                let next = match direction {
                    Direction::Forward => graph.to(arc),
                    Direction::Backward => graph.from(arc),
                };
                let reached = label.cost + arc_cost;
                if reached < self.cost[next as usize] {
                    self.cost[next as usize] = reached;
                    self.arc[next as usize] = arc;
                    self.heap.push(Label { cost: reached, node: next });
                }
            }
        }
    }

    /// The arcs of the forward tree's route to `node`, last arc first; empty for the root.
    fn arcs_back_from<'a>(&'a self, graph: &'a Graph, node: u32) -> impl Iterator<Item = u32> + 'a {
        let mut at = node;
        std::iter::from_fn(move || {
            let arc = self.arc[at as usize];
            (arc != NO_ARC).then(|| {
                at = graph.from(arc);
                arc
            })
        })
    }
}

/// Refuses a cost array that is not one cost per arc, each zero or more (infinite allowed).
pub(crate) fn check_costs(graph: &Graph, cost: &[f64]) -> Result<()> {
    if cost.len() != graph.n_arcs() {
        return Err(Error::new(format!(
            "cost has {} values for {} arcs",
            cost.len(),
            graph.n_arcs()
        )));
    }
    match cost.iter().position(|c| c.is_nan() || *c < 0.0) {
        Some(arc) => Err(Error::new(format!(
            "cost[{arc}] is {}: a cost is zero or more, or infinite",
            cost[arc]
        ))),
        None => Ok(()),
    }
}

/// Refuses a node index that the graph does not have.
fn check_nodes(graph: &Graph, name: &str, nodes: &[u32]) -> Result<()> {
    match nodes.iter().position(|&node| node as usize >= graph.n_nodes()) {
        Some(at) => Err(Error::new(format!(
            "{name}[{at}] is node {}, and there are {} nodes",
            nodes[at],
            graph.n_nodes()
        ))),
        None => Ok(()),
    }
}

/// Refuses a pair list whose arrays differ in length, or that names a node the graph lacks.
pub(crate) fn check_pairs(graph: &Graph, od_origin: &[u32], od_destination: &[u32]) -> Result<()> {
    if od_origin.len() != od_destination.len() {
        return Err(Error::new(format!(
            "od_origin has {} rows and od_destination has {}",
            od_origin.len(),
            od_destination.len()
        )));
    }
    check_nodes(graph, "od_origin", od_origin)?;
    check_nodes(graph, "od_destination", od_destination)
}

/// The rows of a pair list grouped by their origin: the origins in index order, each with its
/// rows in row order.
fn rows_by_origin(od_origin: &[u32]) -> Vec<(u32, Vec<usize>)> {
    let mut rows: Vec<usize> = (0..od_origin.len()).collect();
    rows.sort_by_key(|&row| od_origin[row]); // stable: rows of one origin stay in row order
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    for row in rows {
        match groups.last_mut() {
            Some((origin, its_rows)) if *origin == od_origin[row] => its_rows.push(row),
            _ => groups.push((od_origin[row], vec![row])),
        }
    }
    groups
}

/// Loads each pair's flow on its shortest route.
///
/// Returns the flow on every arc and the least cost of every pair, in the pairs' order. A pair
/// whose destination cannot be reached has an infinite least cost and loads nothing; so does a
/// pair from a node to itself, at cost zero.
///
/// # Errors
/// When an array has the wrong length, a pair names a node the graph lacks, a cost is negative or
/// not a number, a flow is negative or not a finite number, or the threads cannot be started.
pub fn load(
    graph: &Graph,
    cost: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    od_flow: &[f64],
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    check_costs(graph, cost)?;
    check_pairs(graph, od_origin, od_destination)?;
    if od_flow.len() != od_origin.len() {
        return Err(Error::new(format!(
            "od_flow has {} rows and od_origin has {}",
            od_flow.len(),
            od_origin.len()
        )));
    }
    if let Some(row) = od_flow.iter().position(|flow| !flow.is_finite() || *flow < 0.0) {
        return Err(Error::new(format!(
            "od_flow[{row}] is {}: a flow is zero or more",
            od_flow[row]
        )));
    }
    let groups = rows_by_origin(od_origin);
    let mut arc_flow = vec![0.0; graph.n_arcs()];
    let mut least_cost = vec![f64::INFINITY; od_origin.len()];
    for wave in groups.chunks(BLOCK * WAVE) {
        let blocks = map_blocks(threads, wave, BLOCK, |block| {
            let mut tree = Tree::new(graph.n_nodes());
            let mut block_flow = vec![0.0; graph.n_arcs()];
            let mut block_cost = Vec::new();
            for (origin, rows) in block {
                tree.grow(graph, cost, *origin, Direction::Forward);
                for &row in rows {
                    let destination = od_destination[row];
                    let reached = tree.cost[destination as usize];
                    block_cost.push((row, reached));
                    if reached.is_finite() {
                        for arc in tree.arcs_back_from(graph, destination) {
                            block_flow[arc as usize] += od_flow[row];
                        }
                    }
                }
            }
            (block_flow, block_cost)
        })?;
        for (block_flow, block_cost) in blocks {
            for (total, flow) in arc_flow.iter_mut().zip(&block_flow) {
                *total += flow;
            }
            for (row, reached) in block_cost {
                least_cost[row] = reached;
            }
        }
    }
    Ok((arc_flow, least_cost))
}

/// The least cost from each origin to each destination, and for each array of `extras` (one value
/// per arc) its sum along that shortest route.
///
/// Returns the cost matrix, origins by destinations in row order, then one matrix of the same
/// shape per extra. Where a destination cannot be reached the cost is infinite and every extra is
/// not a number.
///
/// # Errors
/// When an array has the wrong length, a node does not exist, a cost is negative or not a
/// number, or the threads cannot be started.
pub fn costs(
    graph: &Graph,
    cost: &[f64],
    origins: &[u32],
    destinations: &[u32],
    extras: &[&[f64]],
    threads: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    check_costs(graph, cost)?;
    check_nodes(graph, "origins", origins)?;
    check_nodes(graph, "destinations", destinations)?;
    if let Some(extra) = extras.iter().position(|extra| extra.len() != graph.n_arcs()) {
        return Err(Error::new(format!(
            "extra {extra} has {} values for {} arcs",
            extras[extra].len(),
            graph.n_arcs()
        )));
    }
    let blocks = map_blocks(threads, origins, BLOCK, |block| {
        let mut tree = Tree::new(graph.n_nodes());
        let mut along = vec![0.0; graph.n_nodes()];
        let mut block_cost = Vec::with_capacity(block.len() * destinations.len());
        let mut block_extras = vec![Vec::with_capacity(block_cost.capacity()); extras.len()];
        for &origin in block {
            tree.grow(graph, cost, origin, Direction::Forward);
            block_cost.extend(destinations.iter().map(|&node| tree.cost[node as usize]));
            for (extra, block_extra) in extras.iter().zip(&mut block_extras) {
                // A node's route is its upstream node's route and one arc more, and the upstream
                // node's cost became final first.
                along.fill(f64::NAN);
                along[origin as usize] = 0.0;
                for &node in tree.order.iter().skip(1) {
                    let arc = tree.arc[node as usize];
                    along[node as usize] = along[graph.from(arc) as usize] + extra[arc as usize];
                }
                block_extra.extend(destinations.iter().map(|&node| along[node as usize]));
            }
        }
        (block_cost, block_extras)
    })?;
    let mut cost_matrix = Vec::with_capacity(origins.len() * destinations.len());
    let mut extra_matrices = vec![Vec::with_capacity(cost_matrix.capacity()); extras.len()];
    for (block_cost, block_extras) in blocks {
        cost_matrix.extend(block_cost);
        for (matrix, block_extra) in extra_matrices.iter_mut().zip(block_extras) {
            matrix.extend(block_extra);
        }
    }
    Ok((cost_matrix, extra_matrices))
}

/// The shortest route of each pair, as its arcs from the origin to the destination.
///
/// Returns the number of arcs of each pair's route, in the pairs' order, and the arcs of all
/// routes one after the other. A pair without a route, or from a node to itself, has no arc.
///
/// # Errors
/// When an array has the wrong length, a pair names a node the graph lacks, a cost is negative or
/// not a number, or the threads cannot be started.
pub fn paths(
    graph: &Graph,
    cost: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    threads: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    check_costs(graph, cost)?;
    check_pairs(graph, od_origin, od_destination)?;
    let groups = rows_by_origin(od_origin);
    let blocks = map_blocks(threads, &groups, BLOCK, |block| {
        let mut tree = Tree::new(graph.n_nodes());
        let mut routes = Vec::new();
        for (origin, rows) in block {
            tree.grow(graph, cost, *origin, Direction::Forward);
            for &row in rows {
                let mut arcs: Vec<u32> = tree.arcs_back_from(graph, od_destination[row]).collect();
                arcs.reverse();
                routes.push((row, arcs));
            }
        }
        routes
    })?;
    let mut by_row: Vec<Vec<u32>> = vec![Vec::new(); od_origin.len()];
    for (row, arcs) in blocks.into_iter().flatten() {
        by_row[row] = arcs;
    }
    let mut lengths = Vec::with_capacity(by_row.len());
    for arcs in &by_row {
        let length = u32::try_from(arcs.len())
            .map_err(|_| Error::new("a route has more arcs than can be counted".to_owned()))?;
        lengths.push(length);
    }
    Ok((lengths, by_row.concat()))
}

/// The least cost from every node to each destination: one backward tree per destination.
///
/// Returns a matrix, destinations by nodes in row order; infinite where a node has no route to
/// the destination.
///
/// # Errors
/// When the cost array has the wrong length, a destination does not exist, a cost is negative or
/// not a number, or the threads cannot be started.
pub fn to_destination(
    graph: &Graph,
    cost: &[f64],
    destinations: &[u32],
    threads: usize,
) -> Result<Vec<f64>> {
    check_costs(graph, cost)?;
    check_nodes(graph, "destinations", destinations)?;
    let blocks = map_blocks(threads, destinations, BLOCK, |block| {
        let mut tree = Tree::new(graph.n_nodes());
        let mut block_cost = Vec::with_capacity(block.len() * graph.n_nodes());
        for &destination in block {
            tree.grow(graph, cost, destination, Direction::Backward);
            block_cost.extend_from_slice(&tree.cost);
        }
        block_cost
    })?;
    Ok(blocks.concat())
}

#[cfg(test)]
mod tests {
    use super::{costs, load, paths, to_destination};
    use crate::graph::Graph;

    const INF: f64 = f64::INFINITY;

    /// Nodes 0 to 3. Arcs: 0: 0->1 (1), 1: 0->2 (4), 2: 1->2 (2), 3: 1->3 (7), 4: 2->3 (1).
    /// By hand: 0 to 1 costs 1; 0 to 2 costs 3 by arcs 0, 2; 0 to 3 costs 4 by arcs 0, 2, 4.
    fn diamond(through: Vec<bool>) -> (Graph, Vec<f64>) {
        let graph = Graph::new(4, vec![0, 0, 1, 1, 2], vec![1, 2, 2, 3, 3], through).unwrap();
        (graph, vec![1.0, 4.0, 2.0, 7.0, 1.0])
    }

    #[test]
    fn a_flow_is_loaded_on_the_route_found_by_hand() {
        let (graph, cost) = diamond(vec![true; 4]);
        let (flow, least) = load(&graph, &cost, &[0, 0], &[3, 2], &[10.0, 5.0], 1).unwrap();
        assert_eq!(least, [4.0, 3.0]);
        assert_eq!(flow, [15.0, 0.0, 15.0, 0.0, 10.0]);
    }

    #[test]
    fn no_forward_route_passes_through_a_node_closed_to_through_routes() {
        // Node 2 closed: 0 to 3 must take arcs 0, 3 at cost 8; node 2 itself is still reached, at 3.
        let (graph, cost) = diamond(vec![true, true, false, true]);
        let (flow, least) = load(&graph, &cost, &[0, 0], &[3, 2], &[10.0, 5.0], 1).unwrap();
        assert_eq!(least, [8.0, 3.0]);
        assert_eq!(flow, [15.0, 0.0, 5.0, 10.0, 0.0]);
    }

    #[test]
    fn a_closed_node_is_still_left_when_it_is_the_origin() {
        // Node 0 closed and the origin: its arcs are followed, the route to 3 costs 4 as before.
        let (graph, cost) = diamond(vec![false, true, true, true]);
        let (_, least) = load(&graph, &cost, &[0], &[3], &[1.0], 1).unwrap();
        assert_eq!(least, [4.0]);
    }

    #[test]
    fn no_backward_route_passes_through_a_closed_node() {
        // To node 3 with node 2 closed: from 0 by arcs 0, 3 at 8 (by node 2 it would be 4); from 1 at 7.
        let (graph, cost) = diamond(vec![true, true, false, true]);
        let to_3 = to_destination(&graph, &cost, &[3], 1).unwrap();
        assert_eq!(to_3[..2], [8.0, 7.0]);
    }

    #[test]
    fn a_closed_node_still_starts_a_backward_route() {
        // Node 2 closed: its own cost to node 3 is its arc's, 1.
        let (graph, cost) = diamond(vec![true, true, false, true]);
        assert_eq!(to_destination(&graph, &cost, &[3], 1).unwrap()[2], 1.0);
    }

    #[test]
    fn a_closed_node_is_still_entered_when_it_is_the_destination() {
        // Node 3 closed and the destination: the costs to it are those of the open graph, 4, 3, 1, 0.
        let (graph, cost) = diamond(vec![true, true, true, false]);
        assert_eq!(to_destination(&graph, &cost, &[3], 1).unwrap(), [4.0, 3.0, 1.0, 0.0]);
    }

    #[test]
    fn an_arc_of_infinite_cost_does_not_exist() {
        // Without arc 2 (1->2): 0 to 3 is arcs 1, 4 at cost 5 (arcs 0, 3 would cost 8).
        let (graph, mut cost) = diamond(vec![true; 4]);
        cost[2] = INF;
        let (flow, least) = load(&graph, &cost, &[0], &[3], &[2.0], 1).unwrap();
        assert_eq!(least, [5.0]);
        assert_eq!(flow, [0.0, 2.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn a_destination_without_a_route_loads_nothing_and_costs_infinity() {
        let (graph, cost) = diamond(vec![true; 4]);
        let (flow, least) = load(&graph, &cost, &[3, 0], &[0, 0], &[9.0, 9.0], 1).unwrap();
        assert_eq!(least, [INF, 0.0]);
        assert_eq!(flow, [0.0; 5]);
    }

    #[test]
    fn an_extra_is_summed_along_the_least_cost_route() {
        // Extra values 10, 20, 30, 40, 50 on arcs 0 to 4. 0 to 3 by arcs 0, 2, 4: 90; 0 to 2: 40.
        let (graph, cost) = diamond(vec![true; 4]);
        let extra = [10.0, 20.0, 30.0, 40.0, 50.0];
        let (cost_matrix, extras) =
            costs(&graph, &cost, &[0, 3], &[3, 2, 0], &[&extra], 1).unwrap();
        assert_eq!(cost_matrix[..3], [4.0, 3.0, 0.0]);
        assert_eq!(extras[0][..3], [90.0, 40.0, 0.0]);
        // From node 3 nothing is reached but itself.
        assert_eq!(cost_matrix[3..], [0.0, INF, INF]);
        assert!(extras[0][3] == 0.0 && extras[0][4].is_nan() && extras[0][5].is_nan());
    }

    #[test]
    fn a_route_is_its_arcs_from_the_origin_to_the_destination() {
        let (graph, cost) = diamond(vec![true; 4]);
        // The pair 0 to 2 (arcs 0 and 2, cost 3; arc 1 alone costs 4) comes after a row without an arc, so that a
        // route put at the wrong row is seen.
        let (lengths, arcs) = paths(&graph, &cost, &[0, 3, 0, 0], &[3, 0, 0, 2], 1).unwrap();
        assert_eq!(lengths, [3, 0, 0, 2]);
        assert_eq!(arcs, [0, 2, 4, 0, 2]);
    }

    #[test]
    fn arrays_of_the_wrong_length_are_refused() {
        let (graph, cost) = diamond(vec![true; 4]);
        assert!(load(&graph, &cost[..4], &[0], &[3], &[1.0], 1).is_err());
        assert!(load(&graph, &cost, &[0], &[3], &[1.0, 2.0], 1).is_err());
        assert!(costs(&graph, &cost, &[0], &[3], &[&cost[..2]], 1).is_err());
        assert!(paths(&graph, &cost, &[0, 1], &[3], 1).is_err());
    }

    #[test]
    fn a_node_that_does_not_exist_is_refused() {
        let (graph, cost) = diamond(vec![true; 4]);
        assert!(load(&graph, &cost, &[0], &[4], &[1.0], 1).is_err());
        assert!(costs(&graph, &cost, &[4], &[3], &[], 1).is_err());
        assert!(paths(&graph, &cost, &[4], &[3], 1).is_err());
        assert!(to_destination(&graph, &cost, &[4], 1).is_err());
    }

    #[test]
    fn a_cost_or_a_flow_that_is_negative_or_not_a_number_is_refused() {
        let (graph, cost) = diamond(vec![true; 4]);
        assert!(load(&graph, &cost, &[0], &[3], &[f64::NAN], 1).is_err());
        assert!(load(&graph, &cost, &[0], &[3], &[-1.0], 1).is_err());
        let negative = [1.0, -4.0, 2.0, 7.0, 1.0];
        assert!(load(&graph, &negative, &[0], &[3], &[1.0], 1).is_err());
        let not_a_number = [1.0, f64::NAN, 2.0, 7.0, 1.0];
        assert!(to_destination(&graph, &not_a_number, &[3], 1).is_err());
    }

    /// A small generator of numbers that look random (a linear congruential generator), so that
    /// the test needs no dependency.
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            u32::try_from((self.0 >> 33) % u64::from(n)).unwrap()
        }
    }

    #[test]
    fn every_result_is_the_same_bit_for_bit_at_1_2_and_8_threads() {
        // 300 nodes, 1 500 arcs, 100 origins (13 blocks), costs that are not round numbers.
        let mut numbers = Numbers(7);
        let n = 300;
        let from: Vec<u32> = (0..1500).map(|_| numbers.below(n)).collect();
        let to: Vec<u32> = (0..1500).map(|_| numbers.below(n)).collect();
        let cost: Vec<f64> = (0..1500).map(|_| f64::from(numbers.below(1000) + 1) / 7.0).collect();
        let graph = Graph::new(n as usize, from, to, vec![true; n as usize]).unwrap();
        let origins: Vec<u32> = (0..100).collect();
        let od_origin: Vec<u32> = (0..2000).map(|_| numbers.below(100)).collect();
        let od_destination: Vec<u32> = (0..2000).map(|_| numbers.below(n)).collect();
        let od_flow: Vec<f64> = (0..2000).map(|_| f64::from(numbers.below(1000)) / 3.0).collect();
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
        let run = |threads: usize| {
            let (flow, least) =
                load(&graph, &cost, &od_origin, &od_destination, &od_flow, threads).unwrap();
            let (matrix, extras) =
                costs(&graph, &cost, &origins, &origins, &[&cost], threads).unwrap();
            let routes = paths(&graph, &cost, &od_origin, &od_destination, threads).unwrap();
            let back = to_destination(&graph, &cost, &origins, threads).unwrap();
            (bits(&flow), bits(&least), bits(&matrix), bits(&extras[0]), routes, bits(&back))
        };
        let one = run(1);
        assert!(one.0.iter().any(|&flow| flow != 0), "nothing was loaded");
        assert!(one == run(2), "2 threads differ from 1");
        assert!(one == run(8), "8 threads differ from 1");
    }
}
