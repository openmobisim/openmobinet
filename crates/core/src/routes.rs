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
//! A second search, `distinct_routes`, is for graphs in which one place is several nodes (a
//! transit stop with its platforms and its lines' calls): each arc may name a group that it
//! reaches, and a route reaches no group twice. That rule cannot be put on Yen's deviations, so
//! the routes are found by growing ways from the origin, cheapest bound first (cost so far + the
//! backward tree's cost on to the destination), never by an arc whose group the way has reached:
//! the ways that arrive come out cheapest first. Of the ways that stand at one node having
//! reached the same groups, only the k cheapest grow on: what such ways can still do is the same,
//! so the others cannot be part of the k cheapest routes. (For that the graph must be such that
//! the nodes a way has passed matter only through the groups it has reached, as in a graph of
//! stops; a node is still never passed twice.)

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
fn route_cost(cost: &[f64], arcs: &[u32]) -> f64 {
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

/// An arc that reaches no group.
pub const NO_GROUP: u32 = u32::MAX;

/// No way before (the origin's way), or no arc (the arc the origin's way came by).
const NONE: u32 = u32::MAX;

/// A way from the origin that may still grow: the node it stands at, its cost so far, the arc it
/// came by and the way it grew from (its index among the ways; `NONE` for the origin's way).
struct Way {
    node: u32,
    cost: f64,
    arc: u32,
    before: u32,
}

/// A way waiting to grow: the least a route through it can cost, and its index.
struct Waiting {
    bound: f64,
    way: u32,
}

impl Ord for Waiting {
    /// The least bound, then the way made first, is the greatest: the heap pops it.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.bound.total_cmp(&self.bound).then_with(|| other.way.cmp(&self.way))
    }
}

impl PartialOrd for Waiting {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Waiting {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Waiting {}

/// The at most `k` cheapest routes from `origin` to `destination` that pass no node twice and
/// reach no group twice, cheapest first, with their costs.
///
/// The list of ways only grows while the pair is searched. At most `k` ways grow on from one node
/// with one set of groups reached: the ways come off the heap cheapest first there (they share
/// the cost to go), so the first `k` are the cheapest. That keeps the list short along a corridor
/// of groups. Where very many sets of groups can be reached below the cost of the k-th route (a
/// dense mesh of lines, or a pair that has no route by the rule), the list can still grow large.
fn k_distinct(
    graph: &Graph,
    cost: &[f64],
    arc_group: &[u32],
    to_go: &[f64],
    origin: u32,
    destination: u32,
    k: usize,
) -> Vec<(f64, Vec<u32>)> {
    let mut found: Vec<(f64, Vec<u32>)> = Vec::new();
    if origin == destination || k == 0 || to_go[origin as usize].is_infinite() {
        return found;
    }
    let mut ways = vec![Way { node: origin, cost: 0.0, arc: NONE, before: NONE }];
    let mut waiting = BinaryHeap::from([Waiting { bound: to_go[origin as usize], way: 0 }]);
    let mut grown: HashMap<(u32, Vec<u32>), usize> = HashMap::new();
    let (mut nodes, mut groups, mut arcs) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(next) = waiting.pop() {
        // The way's nodes, groups and arcs, read back to the origin.
        nodes.clear();
        groups.clear();
        arcs.clear();
        let mut at = next.way;
        while at != NONE {
            let way = &ways[at as usize];
            nodes.push(way.node);
            if way.before != NONE {
                arcs.push(way.arc);
                if arc_group[way.arc as usize] != NO_GROUP {
                    groups.push(arc_group[way.arc as usize]);
                }
            }
            at = way.before;
        }
        let (node, so_far) = (ways[next.way as usize].node, ways[next.way as usize].cost);
        if node == destination {
            arcs.reverse();
            found.push((route_cost(cost, &arcs), arcs.clone()));
            if found.len() == k {
                break;
            }
            continue;
        }
        groups.sort_unstable();
        let already = grown.entry((node, groups.clone())).or_insert(0);
        if *already == k {
            continue; // k cheaper ways stand here having reached the same groups
        }
        *already += 1;
        for &arc in graph.out_arcs(node) {
            let onto = graph.to(arc);
            let closed = onto != destination && !graph.through(onto);
            let group = arc_group[arc as usize];
            if cost[arc as usize].is_infinite()
                || closed
                || to_go[onto as usize].is_infinite()
                || nodes.contains(&onto)
                || (group != NO_GROUP && groups.binary_search(&group).is_ok())
            {
                continue;
            }
            let Ok(index) = u32::try_from(ways.len()) else {
                break; // more ways than can be counted: the routes found so far stand
            };
            let cost_there = so_far + cost[arc as usize];
            ways.push(Way { node: onto, cost: cost_there, arc, before: next.way });
            waiting.push(Waiting { bound: cost_there + to_go[onto as usize], way: index });
        }
    }
    // Cheapest first, ties by the smaller sequence of arcs.
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    found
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
        od_origin,
        od_destination,
        threads,
        |to_go, origin, destination, search| {
            k_routes(graph, cost, to_go, origin, destination, k, search)
        },
    )
}

/// The `k` cheapest routes of each pair that reach no group twice (and pass no node twice),
/// cheapest first, ties by the smaller sequence of arcs. `arc_group` gives for each arc the group
/// it reaches, or `NO_GROUP`. As `shortest_routes` otherwise.
///
/// The graph must be such that the nodes a way has passed matter only through the groups it has
/// reached (as where every node belongs to a group that the arcs into it reach): of the ways at
/// one node with the same groups reached only the `k` cheapest grow on. On a graph without that
/// property a route can be missed when more than one is asked for; use `shortest_routes` there.
///
/// # Errors
/// As `shortest_routes`, and when `arc_group` has not one value per arc.
pub fn distinct_routes(
    graph: &Graph,
    cost: &[f64],
    arc_group: &[u32],
    od_origin: &[u32],
    od_destination: &[u32],
    k: usize,
    threads: usize,
) -> Result<Routes> {
    if arc_group.len() != graph.n_arcs() {
        return Err(Error::new(format!(
            "arc_group has {} values for {} arcs",
            arc_group.len(),
            graph.n_arcs()
        )));
    }
    routes_of_pairs(
        graph,
        cost,
        od_origin,
        od_destination,
        threads,
        |to_go, origin, destination, _| {
            k_distinct(graph, cost, arc_group, to_go, origin, destination, k)
        },
    )
}

/// The routes of every pair by `of_pair` (the backward tree's costs to the destination, the
/// origin, the destination, the thread's search memory), the pairs of one destination sharing its
/// backward tree.
fn routes_of_pairs<F>(
    graph: &Graph,
    cost: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    threads: usize,
    of_pair: F,
) -> Result<Routes>
where
    F: Fn(&[f64], u32, u32, &mut Search) -> Vec<(f64, Vec<u32>)> + Sync,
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
        let mut search = Search::new(graph.n_nodes());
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
    use super::{NO_GROUP, distinct_routes, shortest_routes};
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

    #[test]
    fn on_the_diamond_without_groups_the_routes_are_the_loopless_ones() {
        // (True of this graph, which has no cycle; not of every graph: see `distinct_routes`.)
        let (graph, cost) = diamond(vec![true; 4]);
        let routes = distinct_routes(&graph, &cost, &[NO_GROUP; 5], &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [4.0, 5.0, 8.0]);
        assert_eq!(routes.arcs, [0, 2, 4, 1, 4, 0, 3]);
    }

    #[test]
    fn a_route_that_reaches_a_group_twice_is_none() {
        let (graph, cost) = diamond(vec![true; 4]);
        let group = [7, NO_GROUP, NO_GROUP, NO_GROUP, 7];
        let routes = distinct_routes(&graph, &cost, &group, &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [5.0, 8.0]);
        assert_eq!(routes.arcs, [1, 4, 0, 3]);
    }

    #[test]
    fn k_routes_are_found_however_many_cheaper_ways_reach_a_group_twice() {
        // From 0 to 1: one arc that costs 100; and 40 arcs out to node 2 and 40 arcs back from it,
        // each costing 1 and each reaching group 5. Every way out and back, 1 600 of them at a
        // cost of 2, reaches group 5 twice: the one route is the arc that costs 100.
        let mut from = vec![0];
        let mut to = vec![1];
        let mut cost = vec![100.0];
        let mut group = vec![NO_GROUP];
        for _ in 0..40 {
            from.extend([0, 2]);
            to.extend([2, 1]);
            cost.extend([1.0, 1.0]);
            group.extend([5, 5]);
        }
        let graph = Graph::new(3, from, to, vec![true; 3]).unwrap();
        let routes = distinct_routes(&graph, &cost, &group, &[0], &[1], 6, 1).unwrap();
        assert_eq!(routes.cost, [100.0]);
    }

    #[test]
    fn no_distinct_route_passes_a_node_twice() {
        // Arcs 0->1 (1), 1->2 (1), 2->1 (1), 1->3 (10), 2->3 (10), none reaching a group. From 0 to
        // 3: by 1 (11) and by 1 and 2 (12). Round 1, 2, 1 and on (13) would pass node 1 twice.
        let graph = Graph::new(4, vec![0, 1, 2, 1, 2], vec![1, 2, 1, 3, 3], vec![true; 4]).unwrap();
        let cost = [1.0, 1.0, 1.0, 10.0, 10.0];
        let routes = distinct_routes(&graph, &cost, &[NO_GROUP; 5], &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [11.0, 12.0]);
    }

    #[test]
    fn the_cheapest_distinct_route_comes_first_when_fewer_are_asked_for() {
        let (graph, cost) = diamond(vec![true; 4]);
        let group = [7, NO_GROUP, NO_GROUP, NO_GROUP, 7];
        let routes = distinct_routes(&graph, &cost, &group, &[0], &[3], 1, 1).unwrap();
        assert_eq!(routes.cost, [5.0]);
    }

    #[test]
    fn every_group_a_way_has_reached_is_remembered() {
        // A line of nodes 0 to 4; the arcs reach the groups 7, 8, 9, 7. The one way reaches 7 twice,
        // with two other groups in between: there is no route.
        let graph = Graph::new(5, vec![0, 1, 2, 3], vec![1, 2, 3, 4], vec![true; 5]).unwrap();
        let routes = distinct_routes(&graph, &[1.0; 4], &[7, 8, 9, 7], &[0], &[4], 3, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [0]);
    }

    #[test]
    fn no_distinct_route_takes_an_arc_of_infinite_cost() {
        let (graph, mut cost) = diamond(vec![true; 4]);
        cost[2] = f64::INFINITY; // 1->2: the routes left are arcs 1, 4 (5) and arcs 0, 3 (8)
        let routes = distinct_routes(&graph, &cost, &[NO_GROUP; 5], &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [5.0, 8.0]);
    }

    #[test]
    fn distinct_routes_of_equal_cost_come_by_the_smaller_sequence_of_arcs() {
        // Arcs 0: 0->1 (1), 1: 0->2 (3), 2: 1->2 (2). From 0 to 2 both routes cost 3: the arc 1
        // alone arrives first in the search, and arcs 0, 2 are the smaller sequence.
        let graph = Graph::new(3, vec![0, 0, 1], vec![1, 2, 2], vec![true; 3]).unwrap();
        let cost = [1.0, 3.0, 2.0];
        let routes = distinct_routes(&graph, &cost, &[NO_GROUP; 3], &[0], &[2], 2, 1).unwrap();
        assert_eq!((routes.arcs_per_route, routes.arcs), (vec![2, 1], vec![0, 2, 1]));
    }

    #[test]
    fn a_corridor_without_a_route_is_searched_to_its_end() {
        // Nodes 0 to 16 in a row, four arcs from each to the next, each reaching the next node's
        // group; the last arcs, into node 16, reach group 1 again. No way arrives without
        // reaching group 1 twice. There are 4^15 ways to node 15: only because at most k of the
        // ways at one node with the same groups grow on does the search come to its end.
        let (mut from, mut to, mut group) = (Vec::new(), Vec::new(), Vec::new());
        for node in 0..16_u32 {
            for _ in 0..4 {
                from.push(node);
                to.push(node + 1);
                group.push(if node == 15 { 1 } else { node + 1 });
            }
        }
        let graph = Graph::new(17, from, to, vec![true; 17]).unwrap();
        let routes = distinct_routes(&graph, &[1.0; 64], &group, &[0], &[16], 3, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [0]);
    }

    #[test]
    fn a_long_corridor_of_groups_is_searched_without_growing_every_way() {
        // Nodes 0 to 30 in a row, four arcs from each to the next (costs 1, 2, 3, 4), each reaching
        // the next node's group: 4^30 ways lead from 0 to 30. The three cheapest: all at 1 (30),
        // and one arc at 2 (31), by the first such arc first.
        let (mut from, mut to, mut cost, mut group) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for node in 0..30_u32 {
            for extra in 0..4_u32 {
                from.push(node);
                to.push(node + 1);
                cost.push(1.0 + f64::from(extra));
                group.push(node + 1);
            }
        }
        let graph = Graph::new(31, from, to, vec![true; 31]).unwrap();
        let routes = distinct_routes(&graph, &cost, &group, &[0], &[30], 3, 1).unwrap();
        assert_eq!(routes.cost, [30.0, 31.0, 31.0]);
    }

    #[test]
    fn a_group_array_of_the_wrong_length_is_refused() {
        let (graph, cost) = diamond(vec![true; 4]);
        assert!(distinct_routes(&graph, &cost, &[NO_GROUP; 4], &[0], &[3], 3, 1).is_err());
    }

    #[test]
    fn no_distinct_route_passes_through_a_closed_node() {
        let (graph, cost) = diamond(vec![true, false, true, true]);
        let routes = distinct_routes(&graph, &cost, &[NO_GROUP; 5], &[0], &[3], 3, 1).unwrap();
        assert_eq!(routes.cost, [5.0]);
    }

    #[test]
    fn the_distinct_routes_are_the_same_at_1_2_and_8_threads() {
        let (graph, cost) = diamond(vec![true; 4]);
        let pairs: Vec<u32> = (0..4).collect();
        let (origins, destinations): (Vec<u32>, Vec<u32>) =
            pairs.iter().flat_map(|&o| pairs.iter().map(move |&d| (o, d))).unzip();
        let group = [7, NO_GROUP, NO_GROUP, NO_GROUP, 7];
        let one = distinct_routes(&graph, &cost, &group, &origins, &destinations, 3, 1).unwrap();
        for threads in [2, 8] {
            let other = distinct_routes(&graph, &cost, &group, &origins, &destinations, 3, threads)
                .unwrap();
            assert_eq!(one, other);
        }
    }
}
