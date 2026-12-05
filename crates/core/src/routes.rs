//! The k cheapest loopless routes of a pair (Yen 1971), each search guided by its destination's
//! backward tree.
//!
//! Yen's method: the cheapest route first; then, again and again, every way of leaving a route
//! already found at one of its nodes (the spur node), keeping the route up to there (the root)
//! and searching the cheapest way on from there that does not come back to the root's nodes and
//! does not leave the spur node by an arc that a route already found with the same root takes.
//! The cheapest of all such deviations is the next route.
//!
//! Every spur search is a best-first search ordered by (cost so far + the backward tree's cost
//! from that node to the destination, node index). The tree's cost is the cost of the cheapest
//! way on in the whole graph, so it never overstates the cost in a graph with arcs and nodes
//! taken out: the search is exact and stops as soon as it settles the destination. One backward
//! tree per destination serves all its pairs.
//!
//! As for the trees: an arc of infinite cost does not exist for the call, and no route passes
//! through a node closed to through routes.

use std::collections::{BinaryHeap, HashSet};

use crate::graph::Graph;
use crate::trees::{BLOCK, Direction, Label, Tree, check_costs, check_pairs};
use crate::{Error, Result, map_blocks};

/// The routes of all pairs: for each pair its number of routes, cheapest first; for each route
/// its cost and its number of arcs; and all the routes' arcs one after the other.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Routes {
    /// The number of routes found for each pair, in the pairs' order: at most k.
    pub routes_per_pair: Vec<u32>,
    /// The cost of each route.
    pub cost: Vec<f64>,
    /// The number of arcs of each route.
    pub arcs_per_route: Vec<u32>,
    /// The arcs of every route, from origin to destination, one route after the other.
    pub arcs: Vec<u32>,
}

/// The memory of the spur searches of one thread, reused from search to search: a mark is valid
/// when it equals the current search's number, so nothing is cleared between searches.
struct Search {
    number: u32,
    reached: Vec<u32>,
    settled: Vec<u32>,
    cost: Vec<f64>,
    arc: Vec<u32>,
    barred_node: Vec<bool>,
    heap: BinaryHeap<Label>,
}

impl Search {
    fn new(n_nodes: usize) -> Self {
        Self {
            number: 0,
            reached: vec![0; n_nodes],
            settled: vec![0; n_nodes],
            cost: vec![0.0; n_nodes],
            arc: vec![0; n_nodes],
            barred_node: vec![false; n_nodes],
            heap: BinaryHeap::new(),
        }
    }

    /// The cheapest way from `start` to `destination` that uses no barred node and none of
    /// `barred_arcs`, as its arcs in order; none when there is no way. `to_go` is the backward
    /// tree's cost from every node to the destination.
    fn spur(
        &mut self,
        graph: &Graph,
        cost: &[f64],
        to_go: &[f64],
        start: u32,
        destination: u32,
        barred_arcs: &[u32],
    ) -> Option<Vec<u32>> {
        if to_go[start as usize].is_infinite() {
            return None;
        }
        self.number += 1;
        self.heap.clear();
        self.reached[start as usize] = self.number;
        self.cost[start as usize] = 0.0;
        self.heap.push(Label { cost: to_go[start as usize], node: start });
        while let Some(label) = self.heap.pop() {
            let node = label.node;
            if self.settled[node as usize] == self.number {
                continue;
            }
            self.settled[node as usize] = self.number;
            if node == destination {
                let mut arcs = Vec::new();
                let mut at = destination;
                while at != start {
                    arcs.push(self.arc[at as usize]);
                    at = graph.from(self.arc[at as usize]);
                }
                arcs.reverse();
                return Some(arcs);
            }
            for &arc in graph.out_arcs(node) {
                let next = graph.to(arc);
                let closed = next != destination && !graph.through(next);
                if cost[arc as usize].is_infinite()
                    || closed
                    || self.barred_node[next as usize]
                    || self.settled[next as usize] == self.number
                    || to_go[next as usize].is_infinite()
                    || barred_arcs.contains(&arc)
                {
                    continue;
                }
                let so_far = self.cost[node as usize] + cost[arc as usize];
                if self.reached[next as usize] != self.number || so_far < self.cost[next as usize] {
                    self.reached[next as usize] = self.number;
                    self.cost[next as usize] = so_far;
                    self.arc[next as usize] = arc;
                    self.heap.push(Label { cost: so_far + to_go[next as usize], node: next });
                }
            }
        }
        None
    }
}

/// A route waiting to be the next cheapest: its cost, its arcs, and the number of arcs it shares
/// with the route it leaves (later deviations of it start from there on).
struct Candidate {
    cost: f64,
    arcs: Vec<u32>,
    shared: usize,
}

impl Ord for Candidate {
    /// The cheapest route, then the smaller sequence of arcs, is the greatest: the heap pops it.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| other.arcs.cmp(&self.arcs))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Candidate {}

/// The cost of a route: its arcs' costs added from the origin on.
pub(crate) fn route_cost(cost: &[f64], arcs: &[u32]) -> f64 {
    arcs.iter().map(|&arc| cost[arc as usize]).sum()
}

/// The at most `k` cheapest loopless routes from `origin` to `destination`, cheapest first, with
/// their costs.
fn k_routes(
    graph: &Graph,
    cost: &[f64],
    to_go: &[f64],
    origin: u32,
    destination: u32,
    k: usize,
    search: &mut Search,
) -> Vec<(f64, Vec<u32>)> {
    let mut found: Vec<Candidate> = Vec::new();
    if origin == destination || k == 0 {
        return Vec::new();
    }
    let Some(first) = search.spur(graph, cost, to_go, origin, destination, &[]) else {
        return Vec::new();
    };
    let mut known: HashSet<Vec<u32>> = HashSet::from([first.clone()]);
    let mut waiting: BinaryHeap<Candidate> = BinaryHeap::new();
    found.push(Candidate { cost: route_cost(cost, &first), arcs: first, shared: 0 });
    while found.len() < k {
        let last = &found[found.len() - 1];
        // The root grows arc by arc; its nodes but the spur node are barred from the search.
        for node in last.arcs[..last.shared].iter().map(|&arc| graph.from(arc)) {
            search.barred_node[node as usize] = true;
        }
        for spur_at in last.shared..last.arcs.len() {
            let root = &last.arcs[..spur_at];
            let spur_node = if spur_at == 0 { origin } else { graph.to(root[spur_at - 1]) };
            let barred_arcs: Vec<u32> = found
                .iter()
                .filter(|route| route.arcs.len() > spur_at && route.arcs[..spur_at] == *root)
                .map(|route| route.arcs[spur_at])
                .collect();
            if let Some(onward) =
                search.spur(graph, cost, to_go, spur_node, destination, &barred_arcs)
            {
                let arcs = [root, &onward].concat();
                if known.insert(arcs.clone()) {
                    let cost = route_cost(cost, &arcs);
                    waiting.push(Candidate { cost, arcs, shared: spur_at });
                }
            }
            search.barred_node[spur_node as usize] = true;
        }
        for node in last.arcs.iter().map(|&arc| graph.from(arc)) {
            search.barred_node[node as usize] = false;
        }
        match waiting.pop() {
            Some(next) => found.push(next),
            None => break,
        }
    }
    found.sort_by(|a, b| b.cmp(a)); // cheapest first, ties by the smaller sequence of arcs
    found.into_iter().map(|route| (route.cost, route.arcs)).collect()
}

/// The `k` cheapest loopless routes of each pair, cheapest first, ties by the smaller sequence of
/// arcs. A pair with fewer routes has those it has; a pair from a node to itself has none. When
/// several routes tie at the k-th place, which of them are taken is fixed by the search, the same
/// on every run and at any number of threads.
///
/// # Errors
/// When an array has the wrong length, a pair names a node the graph lacks, a cost is negative or
/// not a number, or the threads cannot be started.
pub fn shortest_routes(
    graph: &Graph,
    cost: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    k: usize,
    threads: usize,
) -> Result<Routes> {
    routes_of_pairs(
        graph,
        cost,
        (od_origin, od_destination),
        threads,
        || Search::new(graph.n_nodes()),
        |to_go, origin, destination, search| {
            k_routes(graph, cost, to_go, origin, destination, k, search)
        },
    )
}

/// The routes of every pair by `of_pair` (the backward tree's costs to the destination, the
/// origin, the destination, the thread's search memory as `memory` makes it), the pairs of one
/// destination sharing its backward tree.
pub(crate) fn routes_of_pairs<F, M, S>(
    graph: &Graph,
    cost: &[f64],
    (od_origin, od_destination): (&[u32], &[u32]),
    threads: usize,
    memory: M,
    of_pair: F,
) -> Result<Routes>
where
    F: Fn(&[f64], u32, u32, &mut S) -> Vec<(f64, Vec<u32>)> + Sync,
    M: Fn() -> S + Sync,
{
    check_costs(graph, cost)?;
    check_pairs(graph, od_origin, od_destination)?;
    // The pairs grouped by their destination, the destinations in index order.
    let mut rows: Vec<usize> = (0..od_origin.len()).collect();
    rows.sort_by_key(|&row| od_destination[row]);
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    for row in rows {
        match groups.last_mut() {
            Some((destination, its)) if *destination == od_destination[row] => its.push(row),
            _ => groups.push((od_destination[row], vec![row])),
        }
    }
    let blocks = map_blocks(threads, &groups, BLOCK, |block| {
        let mut tree = Tree::new(graph.n_nodes());
        let mut search = memory();
        let mut routes = Vec::new();
        for (destination, rows) in block {
            tree.grow(graph, cost, *destination, Direction::Backward);
            for &row in rows {
                routes.push((row, of_pair(&tree.cost, od_origin[row], *destination, &mut search)));
            }
        }
        routes
    })?;
    let mut by_row: Vec<Vec<(f64, Vec<u32>)>> = vec![Vec::new(); od_origin.len()];
    for (row, routes) in blocks.into_iter().flatten() {
        by_row[row] = routes;
    }
    let mut out = Routes::default();
    let too_many = || Error::new("more routes or arcs than can be counted".to_owned());
    for routes in by_row {
        out.routes_per_pair.push(u32::try_from(routes.len()).map_err(|_| too_many())?);
        for (cost, arcs) in routes {
            out.cost.push(cost);
            out.arcs_per_route.push(u32::try_from(arcs.len()).map_err(|_| too_many())?);
            out.arcs.extend(arcs);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::shortest_routes;
    use crate::graph::Graph;

    /// Nodes 0 to 3. Arcs: 0: 0->1 (1), 1: 0->2 (4), 2: 1->2 (2), 3: 1->3 (7), 4: 2->3 (1).
    /// The three routes from 0 to 3, by hand: arcs 0, 2, 4 cost 4; arcs 1, 4 cost 5; arcs 0, 3
    /// cost 8.
    fn diamond(through: Vec<bool>) -> (Graph, Vec<f64>) {
        let graph = Graph::new(4, vec![0, 0, 1, 1, 2], vec![1, 2, 2, 3, 3], through).unwrap();
        (graph, vec![1.0, 4.0, 2.0, 7.0, 1.0])
    }

    #[test]
    fn the_three_routes_of_the_diamond_come_cheapest_first() {
        let (graph, cost) = diamond(vec![true; 4]);
        let routes = shortest_routes(&graph, &cost, &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [3]);
        assert_eq!(routes.cost, [4.0, 5.0, 8.0]);
        assert_eq!(routes.arcs_per_route, [3, 2, 2]);
        assert_eq!(routes.arcs, [0, 2, 4, 1, 4, 0, 3]);
    }

    #[test]
    fn k_limits_the_number_of_routes() {
        let (graph, cost) = diamond(vec![true; 4]);
        let routes = shortest_routes(&graph, &cost, &[0], &[3], 2, 1).unwrap();
        assert_eq!(routes.cost, [4.0, 5.0]);
    }

    #[test]
    fn a_pair_with_fewer_routes_than_k_has_those_it_has() {
        let (graph, cost) = diamond(vec![true; 4]);
        let routes = shortest_routes(&graph, &cost, &[0], &[3], 6, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [3]);
    }

    #[test]
    fn no_route_passes_through_a_closed_node() {
        // Node 2 closed: only arcs 0, 3 are left, at cost 8.
        let (graph, cost) = diamond(vec![true, true, false, true]);
        let routes = shortest_routes(&graph, &cost, &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [8.0]);
        assert_eq!(routes.arcs, [0, 3]);
    }

    #[test]
    fn an_arc_of_infinite_cost_is_in_no_route() {
        // Without arc 2 (1->2): arcs 1, 4 at cost 5 and arcs 0, 3 at cost 8.
        let (graph, mut cost) = diamond(vec![true; 4]);
        cost[2] = f64::INFINITY;
        let routes = shortest_routes(&graph, &cost, &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [5.0, 8.0]);
    }

    #[test]
    fn a_pair_without_a_route_and_a_node_to_itself_have_none() {
        let (graph, cost) = diamond(vec![true; 4]);
        let routes = shortest_routes(&graph, &cost, &[3, 0], &[0, 0], 3, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [0, 0]);
    }

    #[test]
    fn routes_of_equal_cost_come_by_the_smaller_sequence_of_arcs() {
        // Two arcs side by side from 0 to 1, both costing 1, then 1->2: the route by arc 0 first.
        let graph = Graph::new(3, vec![0, 0, 1], vec![1, 1, 2], vec![true; 3]).unwrap();
        let routes = shortest_routes(&graph, &[1.0, 1.0, 1.0], &[0], &[2], 2, 1).unwrap();
        assert_eq!(routes.arcs, [0, 2, 1, 2]);
    }

    #[test]
    fn the_routes_are_the_same_at_1_2_and_8_threads() {
        // A ring of 40 nodes with chords, every node a destination (five blocks).
        let n = 40u32;
        let mut from = Vec::new();
        let mut to = Vec::new();
        let mut cost = Vec::new();
        for i in 0..n {
            for (step, c) in [(1, 1.0), (3, 2.5), (7, 6.25)] {
                from.push(i);
                to.push((i + step) % n);
                cost.push(c + f64::from(i) / 64.0);
            }
        }
        let graph = Graph::new(n as usize, from, to, vec![true; n as usize]).unwrap();
        let origins: Vec<u32> = (0..n).map(|i| (i * 7 + 3) % n).collect();
        let destinations: Vec<u32> = (0..n).collect();
        let one = shortest_routes(&graph, &cost, &origins, &destinations, 4, 1).unwrap();
        assert!(one.routes_per_pair.iter().all(|&count| count == 4));
        assert_eq!(one, shortest_routes(&graph, &cost, &origins, &destinations, 4, 2).unwrap());
        assert_eq!(one, shortest_routes(&graph, &cost, &origins, &destinations, 4, 8).unwrap());
    }

    // Routes that reach no group twice. On the diamond, arcs 0 (0->1) and 4 (2->3) may reach one
    // group: then the cheapest route, arcs 0, 2, 4, reaches it twice and is no route.
}
