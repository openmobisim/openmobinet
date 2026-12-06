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
//!
//! With a `Penalty`, the routes after a pair's first are made to differ. The next route is the
//! cheapest at raised costs that is not one of the routes found: every arc that n of the routes
//! found take costs `link` times n times its cost more, and `path_size` times its share of the
//! first route's length times n / (n + 1) more. (For a route as long as the first, the second
//! raise adds up to `path_size` times one minus the route's path size among the routes found and
//! itself; a first route of length 0 gives no such raise.) It is found by Yen's method on the
//! raised costs. With a penalty that is not small that method seldom goes past its first search,
//! because the routes found then cost clearly more than the others; with a very small one it must
//! step past them, and the search can take longer than without a penalty. The backward tree of the plain costs
//! bounds the raised cost to go from below, so every search stays exact. The routes come back
//! cheapest first at their plain costs, ties by the smaller sequence of arcs. Without a penalty
//! (both 0) they are Yen's.

use std::collections::{BinaryHeap, HashMap, HashSet};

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
    /// The raised costs of a search with a penalty (made at its first pair, then kept plain
    /// between pairs).
    raised: Vec<f64>,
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
            raised: Vec::new(),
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

/// The at most `k` cheapest loopless routes from `origin` to `destination` that are not in `skip`,
/// cheapest first, with their costs.
#[allow(clippy::too_many_arguments)]
fn k_routes(
    graph: &Graph,
    cost: &[f64],
    to_go: &[f64],
    origin: u32,
    destination: u32,
    k: usize,
    skip: &HashSet<Vec<u32>>,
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
    let mut new = usize::from(!skip.contains(&first));
    found.push(Candidate { cost: route_cost(cost, &first), arcs: first, shared: 0 });
    while new < k {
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
            Some(next) => {
                new += usize::from(!skip.contains(&next.arcs));
                found.push(next);
            }
            None => break,
        }
    }
    found.retain(|route| !skip.contains(&route.arcs));
    found.sort_by(|a, b| b.cmp(a)); // cheapest first, ties by the smaller sequence of arcs
    found.into_iter().map(|route| (route.cost, route.arcs)).collect()
}

/// How the routes after a pair's first are made to differ (see the module's text). With both
/// numbers 0 the routes are the k cheapest.
#[derive(Debug, Clone, Copy)]
pub struct Penalty<'a> {
    /// For each route found that takes an arc, the arc costs this share of its cost more.
    pub link: f64,
    /// The cost added to a route as long as the first that the routes found cover entirely, less
    /// as they cover less of it.
    pub path_size: f64,
    /// The length of every arc: read only with a path-size penalty.
    pub length: &'a [f64],
}

impl Penalty<'_> {
    /// No penalty: the k cheapest routes.
    pub const NONE: Penalty<'static> = Penalty { link: 0.0, path_size: 0.0, length: &[] };

    fn is_none(&self) -> bool {
        self.link == 0.0 && self.path_size == 0.0
    }

    fn check(&self, graph: &Graph) -> Result<()> {
        for (name, value) in [("link", self.link), ("path_size", self.path_size)] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Error::new(format!("the {name} penalty is {value}; it is 0 or more")));
            }
        }
        if self.path_size > 0.0 {
            if self.length.len() != graph.n_arcs() {
                return Err(Error::new(format!(
                    "length has {} values for {} arcs",
                    self.length.len(),
                    graph.n_arcs()
                )));
            }
            if let Some(arc) = self.length.iter().position(|&l| !(l.is_finite() && l >= 0.0)) {
                return Err(Error::new(format!("the length of arc {arc} is not 0 or more")));
            }
        }
        Ok(())
    }
}

/// At most `k` routes from `origin` to `destination` that differ by `penalty`: the cheapest first,
/// then each the cheapest at the costs the routes found raise (the module's text); cheapest first
/// at their plain costs.
#[allow(clippy::too_many_arguments)]
fn penalised_routes(
    graph: &Graph,
    cost: &[f64],
    to_go: &[f64],
    origin: u32,
    destination: u32,
    k: usize,
    penalty: &Penalty,
    search: &mut Search,
) -> Vec<(f64, Vec<u32>)> {
    let mut found: HashSet<Vec<u32>> = HashSet::new();
    let mut routes: Vec<Vec<u32>> =
        k_routes(graph, cost, to_go, origin, destination, 1, &found, search)
            .into_iter()
            .map(|(_, arcs)| arcs)
            .collect();
    if search.raised.len() != cost.len() {
        search.raised = cost.to_vec();
    }
    let first_length: f64 = match (penalty.path_size > 0.0, routes.first()) {
        (true, Some(first)) => first.iter().map(|&arc| penalty.length[arc as usize]).sum(),
        _ => 0.0,
    };
    // How many of the routes found take each arc.
    let mut taken: HashMap<u32, u32> = HashMap::new();
    while !routes.is_empty() && routes.len() < k {
        let last = &routes[routes.len() - 1];
        for &arc in last {
            let times = taken.entry(arc).or_insert(0);
            *times += 1;
            let n = f64::from(*times);
            let a = arc as usize;
            let mut raised = cost[a] * (1.0 + penalty.link * n);
            if first_length > 0.0 {
                raised += penalty.path_size * penalty.length[a] / first_length * n / (n + 1.0);
            }
            search.raised[a] = raised;
        }
        found.insert(last.clone());
        let raised = std::mem::take(&mut search.raised);
        let next = k_routes(graph, &raised, to_go, origin, destination, 1, &found, search);
        search.raised = raised;
        match next.into_iter().next() {
            Some((_, arcs)) => routes.push(arcs),
            None => break,
        }
    }
    for &arc in taken.keys() {
        search.raised[arc as usize] = cost[arc as usize];
    }
    let mut out: Vec<(f64, Vec<u32>)> =
        routes.into_iter().map(|arcs| (route_cost(cost, &arcs), arcs)).collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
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
            k_routes(graph, cost, to_go, origin, destination, k, &HashSet::new(), search)
        },
    )
}

/// At most `k` loopless routes of each pair that differ by `penalty` (the module's text), cheapest
/// first; with `Penalty::NONE` those of `shortest_routes`.
///
/// # Errors
/// As `shortest_routes`, and when a penalty is negative or not a number, or (with a path-size
/// penalty) `penalty.length` has not one length of 0 or more per arc.
pub fn differing_routes(
    graph: &Graph,
    cost: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    k: usize,
    penalty: &Penalty,
    threads: usize,
) -> Result<Routes> {
    penalty.check(graph)?;
    if penalty.is_none() {
        return shortest_routes(graph, cost, od_origin, od_destination, k, threads);
    }
    routes_of_pairs(
        graph,
        cost,
        (od_origin, od_destination),
        threads,
        || Search::new(graph.n_nodes()),
        |to_go, origin, destination, search| {
            penalised_routes(graph, cost, to_go, origin, destination, k, penalty, search)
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
    use super::{Penalty, differing_routes, shortest_routes};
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

    // Routes that differ by a penalty. Nodes 0 to 3. Arcs: 0: 0->1 (5, 500 m), 1: 1->3 (5, 500 m),
    // 2: 0->2 (2.6, 260 m), 3: 2->1 (2.6, 260 m), 4: 0->3 (11, 1 100 m). By hand: route A, arcs
    // 0, 1, costs 10 and is 1 000 m long; route B, arcs 2, 3, 1, a side-step off A, costs 10.2 and
    // shares A's arc 1; route C, arc 4, costs 11 and shares nothing.
    fn side_step() -> (Graph, Vec<f64>, Vec<f64>) {
        let graph = Graph::new(4, vec![0, 1, 0, 2, 0], vec![1, 3, 2, 1, 3], vec![true; 4]).unwrap();
        (graph, vec![5.0, 5.0, 2.6, 2.6, 11.0], vec![500.0, 500.0, 260.0, 260.0, 1100.0])
    }

    fn routes_of(found: &super::Routes) -> Vec<Vec<u32>> {
        let mut at = 0;
        found
            .arcs_per_route
            .iter()
            .map(|&n| {
                at += n as usize;
                found.arcs[at - n as usize..at].to_vec()
            })
            .collect()
    }

    #[test]
    fn without_a_penalty_the_routes_are_the_cheapest() {
        let (graph, cost, length) = side_step();
        let none = Penalty { link: 0.0, path_size: 0.0, length: &length };
        let found = differing_routes(&graph, &cost, &[0], &[3], 2, &none, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![2, 3, 1]]);
    }

    #[test]
    fn a_small_link_penalty_keeps_the_side_step() {
        // After A, arcs 0 and 1 cost 10 % more: B costs 2.6 + 2.6 + 5.5 = 10.7 < C's 11.
        let (graph, cost, _) = side_step();
        let penalty = Penalty { link: 0.1, path_size: 0.0, length: &[] };
        let found = differing_routes(&graph, &cost, &[0], &[3], 2, &penalty, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![2, 3, 1]]);
    }

    #[test]
    fn a_larger_link_penalty_takes_the_route_that_shares_nothing() {
        // After A, arcs 0 and 1 cost 30 % more: B costs 2.6 + 2.6 + 6.5 = 11.7 > C's 11.
        let (graph, cost, _) = side_step();
        let penalty = Penalty { link: 0.3, path_size: 0.0, length: &[] };
        let found = differing_routes(&graph, &cost, &[0], &[3], 2, &penalty, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![4]]);
        assert_eq!(found.cost, vec![10.0, 11.0]);
    }

    #[test]
    fn the_routes_that_differ_come_cheapest_first_at_their_own_costs() {
        // With 3 routes at a link penalty of 0.3: A, then C (as above), then B at 11.7; at their
        // own costs B (10.2) comes before C (11).
        let (graph, cost, _) = side_step();
        let penalty = Penalty { link: 0.3, path_size: 0.0, length: &[] };
        let found = differing_routes(&graph, &cost, &[0], &[3], 3, &penalty, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![2, 3, 1], vec![4]]);
        assert_eq!(found.cost, vec![10.0, 10.2, 11.0]);
    }

    #[test]
    fn a_path_size_penalty_raises_a_shared_link_by_its_share_of_the_first_route() {
        // After A, arc 1 (500 m of A's 1 000 m, taken once) costs q * 0.5 * 1/2 more: B costs
        // 10.2 + q / 4. At q = 2, 10.7 < 11: B; at q = 4, 11.2 > 11: C.
        let (graph, cost, length) = side_step();
        let two = Penalty { link: 0.0, path_size: 2.0, length: &length };
        let found = differing_routes(&graph, &cost, &[0], &[3], 2, &two, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![2, 3, 1]]);
        let four = Penalty { link: 0.0, path_size: 4.0, length: &length };
        let found = differing_routes(&graph, &cost, &[0], &[3], 2, &four, 1).unwrap();
        assert_eq!(routes_of(&found), vec![vec![0, 1], vec![4]]);
    }

    #[test]
    fn a_negative_penalty_and_a_missing_length_are_refused() {
        let (graph, cost, length) = side_step();
        let negative = Penalty { link: -0.1, path_size: 0.0, length: &length };
        assert!(differing_routes(&graph, &cost, &[0], &[3], 2, &negative, 1).is_err());
        let missing = Penalty { link: 0.0, path_size: 1.0, length: &length[..4] };
        assert!(differing_routes(&graph, &cost, &[0], &[3], 2, &missing, 1).is_err());
    }

    /// A small generator of numbers that look random (a linear congruential generator).
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((self.0 >> 33) % u64::from(n)).unwrap()
        }
    }

    /// Every loopless route from `at` to `destination` not through `passed`, by trying every arc.
    fn every_route(
        graph: &Graph,
        at: u32,
        destination: u32,
        passed: &mut Vec<u32>,
    ) -> Vec<Vec<u32>> {
        if at == destination {
            return vec![Vec::new()];
        }
        passed.push(at);
        let mut all = Vec::new();
        for &arc in graph.out_arcs(at) {
            let next = graph.to(arc);
            if !passed.contains(&next) {
                for mut rest in every_route(graph, next, destination, passed) {
                    rest.insert(0, arc);
                    all.push(rest);
                }
            }
        }
        passed.pop();
        all
    }

    #[test]
    fn the_routes_that_differ_are_those_a_brute_force_picks_one_by_one() {
        // On 200 small graphs with costs and lengths without ties: the first route is the
        // cheapest of all; each next the cheapest of the others at the costs the routes picked
        // raise, by the rule of the module's text, tried on every loopless route.
        let mut numbers = Numbers(7);
        for _ in 0..200 {
            let n_nodes = 5 + numbers.below(4);
            let n_arcs = 10 + numbers.below(16) as usize;
            let (mut from, mut to) = (Vec::new(), Vec::new());
            while from.len() < n_arcs {
                let (a, b) = (numbers.below(n_nodes), numbers.below(n_nodes));
                if a != b {
                    from.push(a);
                    to.push(b);
                }
            }
            let cost: Vec<f64> =
                (0..n_arcs).map(|_| 1.0 + f64::from(numbers.below(1000)) / 97.0).collect();
            let length: Vec<f64> =
                (0..n_arcs).map(|_| 50.0 + f64::from(numbers.below(1000))).collect();
            let link = f64::from(numbers.below(5)) / 10.0;
            let path_size = f64::from(numbers.below(5));
            let graph =
                Graph::new(n_nodes as usize, from, to, vec![true; n_nodes as usize]).unwrap();
            let penalty = Penalty { link, path_size, length: &length };
            let found = differing_routes(&graph, &cost, &[0], &[1], 4, &penalty, 1).unwrap();
            let mut left = every_route(&graph, 0, 1, &mut Vec::new());
            let plain = |route: &Vec<u32>| route.iter().map(|&a| cost[a as usize]).sum::<f64>();
            let mut picked: Vec<Vec<u32>> = Vec::new();
            while picked.len() < 4 && !left.is_empty() {
                let first_length: f64 =
                    picked.first().map_or(0.0, |r| r.iter().map(|&a| length[a as usize]).sum());
                let raised = |route: &Vec<u32>| {
                    route
                        .iter()
                        .map(|&a| {
                            let n = f64::from(
                                u32::try_from(picked.iter().filter(|r| r.contains(&a)).count())
                                    .unwrap(),
                            );
                            let mut c = cost[a as usize] * (1.0 + link * n);
                            if first_length > 0.0 {
                                c += path_size * length[a as usize] / first_length * n / (n + 1.0);
                            }
                            c
                        })
                        .sum::<f64>()
                };
                let best = (0..left.len())
                    .min_by(|&i, &j| raised(&left[i]).total_cmp(&raised(&left[j])))
                    .unwrap();
                picked.push(left.swap_remove(best));
            }
            picked.sort_by(|a, b| plain(a).total_cmp(&plain(b)));
            assert_eq!(routes_of(&found), picked);
        }
    }

    #[test]
    fn the_routes_that_differ_of_many_pairs_are_those_of_each_pair_alone() {
        // The raised costs of one pair must not reach the next pair of the same thread.
        let n = 30u32;
        let (mut from, mut to, mut cost) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for (step, c) in [(1, 1.0), (2, 2.25), (5, 5.75)] {
                from.push(i);
                to.push((i + step) % n);
                cost.push(c + f64::from(i % 7) / 16.0);
            }
        }
        let graph = Graph::new(n as usize, from, to, vec![true; n as usize]).unwrap();
        let length = vec![100.0; cost.len()];
        let penalty = Penalty { link: 0.2, path_size: 0.5, length: &length };
        let origins: Vec<u32> = (0..n).map(|i| (i * 11 + 4) % n).collect();
        let destinations: Vec<u32> = (0..n).map(|i| (i * 3) % n).collect();
        let together =
            differing_routes(&graph, &cost, &origins, &destinations, 4, &penalty, 1).unwrap();
        let mut alone = super::Routes::default();
        for (&origin, &destination) in origins.iter().zip(&destinations) {
            let one =
                differing_routes(&graph, &cost, &[origin], &[destination], 4, &penalty, 1).unwrap();
            alone.routes_per_pair.extend(one.routes_per_pair);
            alone.cost.extend(one.cost);
            alone.arcs_per_route.extend(one.arcs_per_route);
            alone.arcs.extend(one.arcs);
        }
        assert_eq!(together, alone);
    }

    #[test]
    fn the_routes_that_differ_are_the_same_at_1_2_and_8_threads() {
        let n = 40u32;
        let (mut from, mut to, mut cost) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for (step, c) in [(1, 1.0), (3, 2.5), (7, 6.25)] {
                from.push(i);
                to.push((i + step) % n);
                cost.push(c + f64::from(i) / 64.0);
            }
        }
        let graph = Graph::new(n as usize, from, to, vec![true; n as usize]).unwrap();
        let length = vec![100.0; cost.len()];
        let penalty = Penalty { link: 0.2, path_size: 0.5, length: &length };
        let origins: Vec<u32> = (0..n).map(|i| (i * 7 + 3) % n).collect();
        let destinations: Vec<u32> = (0..n).collect();
        let one = differing_routes(&graph, &cost, &origins, &destinations, 4, &penalty, 1).unwrap();
        for threads in [2, 8] {
            let other =
                differing_routes(&graph, &cost, &origins, &destinations, 4, &penalty, threads)
                    .unwrap();
            assert_eq!(one, other);
        }
    }
}
