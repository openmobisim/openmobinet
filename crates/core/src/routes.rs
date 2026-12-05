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
//!
//! The sets of groups can multiply the ways where groups are joined in many ways, most of all
//! when the cheap way on to the destination leads through a group already reached. A pair whose
//! search makes more ways than a search by node alone could is therefore searched again with a
//! backward tree per group reached: the cost to go without that group's arcs. A way that cannot
//! arrive is then not made, nor one that must cost more than the k-th route. The routes are the
//! same; see `Pair::bounded`. What stays without a bound: a pair with very many ways that are no
//! dearer than its k-th route by any one group's tree, or with fewer than k routes where every
//! way can still arrive by any one group's tree.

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

/// How far above the cost of the k-th route a way's least cost may lie before the way is left
/// out: far more than the rounding of a sum of costs, far less than any difference between routes.
const ROUNDING: f64 = 1e-9;

/// For one destination, the least cost from every node on to it without the arcs that reach one
/// group: what a way that has reached the group must at least still pay, and infinite where such
/// a way cannot arrive at all. One backward tree per group, grown when first asked for and kept
/// for the destination's other pairs.
struct Without {
    destination: u32,
    to_go: HashMap<u32, Vec<f64>>,
    tree: Option<Tree>,
    cost: Vec<f64>,
}

impl Without {
    fn new() -> Self {
        Self { destination: NONE, to_go: HashMap::new(), tree: None, cost: Vec::new() }
    }

    /// The least a way must still pay from `node` when it has reached `groups` and `group`: the
    /// greatest of `plain`, the cost to go by any arc, and the costs to go without each of those
    /// groups alone.
    fn least(&mut self, pair: &Pair, plain: f64, node: u32, groups: &[u32], group: u32) -> f64 {
        if self.destination != pair.destination {
            self.to_go.clear();
            self.destination = pair.destination;
        }
        if group != NO_GROUP && !self.to_go.contains_key(&group) {
            self.cost.clear();
            let costs = pair.cost.iter().zip(pair.arc_group);
            self.cost
                .extend(costs.map(|(&cost, &its)| if its == group { f64::INFINITY } else { cost }));
            let tree = self.tree.get_or_insert_with(|| Tree::new(pair.graph.n_nodes()));
            tree.grow(pair.graph, &self.cost, pair.destination, Direction::Backward);
            self.to_go.insert(group, tree.cost.clone());
        }
        let without = |group| self.to_go.get(group).map_or(plain, |tree| tree[node as usize]);
        groups.iter().chain(&[group]).map(without).fold(plain, f64::max)
    }
}

/// One pair to search, with the graph, the arcs' costs and groups, and the backward tree's cost
/// from every node to the destination.
struct Pair<'a> {
    graph: &'a Graph,
    cost: &'a [f64],
    arc_group: &'a [u32],
    to_go: &'a [f64],
    origin: u32,
    destination: u32,
    k: usize,
}

impl Pair<'_> {
    /// The at most `k` cheapest routes of the pair that pass no node twice and reach no group
    /// twice, cheapest first, with their costs.
    ///
    /// First the plain search. Were the ways counted by their node alone, at most `k` would grow
    /// from each node and the search could make no more than `k` ways for every arc of the graph.
    /// A search that has made more is one whose ways multiply with the sets of groups they have
    /// reached (lines that cross in many ways, or a pair without a route by the rule): it is given
    /// up and the pair is searched with bounds by group instead (`bounded`), to the same routes.
    fn routes(&self, without: &mut Without) -> Vec<(f64, Vec<u32>)> {
        if self.origin == self.destination
            || self.k == 0
            || self.to_go[self.origin as usize].is_infinite()
        {
            return Vec::new();
        }
        match self.search(None, false, f64::INFINITY, self.most()) {
            Some(found) => found,
            None => self.bounded(without),
        }
    }

    /// The most ways a search by node alone could make: `k` for every arc of the graph.
    fn most(&self) -> usize {
        self.k.saturating_mul(self.graph.n_arcs())
    }

    /// The routes of the plain search, found with the costs to go without each group reached
    /// (`Without`), a backward tree per group. A way that cannot arrive without reaching a group
    /// again is not made. And a first search, ordered by those sharper costs, finds what the k-th
    /// route costs; the search proper, in the plain search's order, then makes no way that must
    /// cost more.
    ///
    /// Neither rule changes the routes. Whether a way is left out depends only on its node, its
    /// groups and its cost, and a dearer way at the same node with the same groups is left out
    /// with it: of the ways that stand at one node having reached the same groups, those left out
    /// are the last to come off the heap, so the others grow on or not exactly as in the plain
    /// search, and in the same order. A way left out never arrives, or arrives (as does every way
    /// grown from it) at more than the k-th route costs, when the search has ended. Should the
    /// search proper end with fewer than `k` routes under a limit (the first search's k-th cost
    /// was below the plain search's, which a graph of stops does not do), it is run again
    /// without a limit.
    ///
    /// The first search only saves work, so it is given up like the plain one when it makes more
    /// ways than `most`: the sharper costs do not hold this pair's ways back, and the search
    /// proper then runs once, without a limit.
    fn bounded(&self, without: &mut Without) -> Vec<(f64, Vec<u32>)> {
        let limit = match self.search(Some(without), true, f64::INFINITY, self.most()) {
            Some(first) if first.len() == self.k => first[self.k - 1].0 * (1.0 + ROUNDING),
            _ => f64::INFINITY,
        };
        let found = self.search(Some(without), false, limit, usize::MAX).unwrap_or_default();
        if found.len() == self.k || limit.is_infinite() {
            return found;
        }
        self.search(Some(without), false, f64::INFINITY, usize::MAX).unwrap_or_default()
    }

    /// One search: ways grow from the origin, least bound first, and those that arrive are the
    /// routes, until there are `k`. At most `k` ways grow on from one node with one set of groups
    /// reached: they come off the heap cheapest first there, so the first `k` are the cheapest.
    ///
    /// With `without`, a way is made only if it can still arrive without the arcs of any one group
    /// it has reached, at a cost of at most `limit` in all; and with `sharper` the ways are ordered
    /// by that cost instead of the plain cost to go. None when more than `most` ways were made.
    fn search(
        &self,
        mut without: Option<&mut Without>,
        sharper: bool,
        limit: f64,
        most: usize,
    ) -> Option<Vec<(f64, Vec<u32>)>> {
        let (cost, to_go) = (self.cost, self.to_go);
        let mut found: Vec<(f64, Vec<u32>)> = Vec::new();
        let mut ways = vec![Way { node: self.origin, cost: 0.0, arc: NONE, before: NONE }];
        let mut waiting =
            BinaryHeap::from([Waiting { bound: to_go[self.origin as usize], way: 0 }]);
        let mut grown: HashMap<(u32, Vec<u32>), usize> = HashMap::new();
        let (mut nodes, mut groups, mut arcs) = (Vec::new(), Vec::new(), Vec::new());
        while let Some(next) = waiting.pop() {
            if ways.len() > most {
                return None;
            }
            self.read_back(&ways, next.way, &mut nodes, &mut groups, &mut arcs);
            let (node, so_far) = (ways[next.way as usize].node, ways[next.way as usize].cost);
            if node == self.destination {
                arcs.reverse();
                found.push((route_cost(cost, &arcs), arcs.clone()));
                if found.len() == self.k {
                    break;
                }
                continue;
            }
            let already = grown.entry((node, groups.clone())).or_insert(0);
            if *already == self.k {
                continue; // k cheaper ways stand here having reached the same groups
            }
            *already += 1;
            for &arc in self.graph.out_arcs(node) {
                let onto = self.graph.to(arc);
                let closed = onto != self.destination && !self.graph.through(onto);
                let group = self.arc_group[arc as usize];
                if cost[arc as usize].is_infinite()
                    || closed
                    || to_go[onto as usize].is_infinite()
                    || nodes.contains(&onto)
                    || (group != NO_GROUP && groups.binary_search(&group).is_ok())
                {
                    continue;
                }
                let cost_there = so_far + cost[arc as usize];
                let mut bound = cost_there + to_go[onto as usize];
                if let Some(without) = without.as_deref_mut() {
                    let least = cost_there
                        + without.least(self, to_go[onto as usize], onto, &groups, group);
                    if least.is_infinite() || least > limit {
                        continue; // it cannot arrive, or only at more than the k-th route costs
                    }
                    if sharper {
                        bound = least;
                    }
                }
                let Ok(index) = u32::try_from(ways.len()) else {
                    break; // more ways than can be counted: the routes found so far stand
                };
                ways.push(Way { node: onto, cost: cost_there, arc, before: next.way });
                waiting.push(Waiting { bound, way: index });
            }
        }
        // Cheapest first, ties by the smaller sequence of arcs.
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Some(found)
    }

    /// The nodes, the groups reached (sorted) and the arcs (last first) of the way `at`, read back
    /// to the origin.
    fn read_back(
        &self,
        ways: &[Way],
        mut at: u32,
        nodes: &mut Vec<u32>,
        groups: &mut Vec<u32>,
        arcs: &mut Vec<u32>,
    ) {
        nodes.clear();
        groups.clear();
        arcs.clear();
        while at != NONE {
            let way = &ways[at as usize];
            nodes.push(way.node);
            if way.before != NONE {
                arcs.push(way.arc);
                if self.arc_group[way.arc as usize] != NO_GROUP {
                    groups.push(self.arc_group[way.arc as usize]);
                }
            }
            at = way.before;
        }
        groups.sort_unstable();
    }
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
        (od_origin, od_destination),
        threads,
        Without::new,
        |to_go, origin, destination, without| {
            Pair { graph, cost, arc_group, to_go, origin, destination, k }.routes(without)
        },
    )
}

/// The routes of every pair by `of_pair` (the backward tree's costs to the destination, the
/// origin, the destination, the thread's search memory as `memory` makes it), the pairs of one
/// destination sharing its backward tree.
fn routes_of_pairs<F, M, S>(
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
    use super::{NO_GROUP, Pair, Without, distinct_routes, shortest_routes};
    use crate::graph::Graph;
    use crate::trees::{Direction, Tree};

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

    // The search with bounds by group. A mesh: nodes 0 to n - 1, an arc from each to every other
    // (cost 1) that reaches the group of the node it leads to. The origin is node n, with one arc
    // to node 0 (cost 1) that reaches group 0; the destinations are the nodes from n + 1 on,
    // entered by `exits` (from, to, cost, group). The ways through the mesh are as many as the
    // orders of its nodes.
    fn mesh(n: u32, exits: &[(u32, u32, f64, u32)]) -> (Graph, Vec<f64>, Vec<u32>) {
        let (mut from, mut to, mut cost, mut group) = (vec![n], vec![0], vec![1.0], vec![0]);
        for a in 0..n {
            for b in (0..n).filter(|&b| b != a) {
                from.push(a);
                to.push(b);
                cost.push(1.0);
                group.push(b);
            }
        }
        for &(node, destination, its_cost, its_group) in exits {
            from.push(node);
            to.push(destination);
            cost.push(its_cost);
            group.push(its_group);
        }
        let n_nodes = exits.iter().map(|exit| exit.1).max().unwrap() as usize + 1;
        (Graph::new(n_nodes, from, to, vec![true; n_nodes]).unwrap(), cost, group)
    }

    #[test]
    fn a_pair_without_a_route_through_a_mesh_of_groups_has_none() {
        // Every arc into the destination reaches group 0, which every way reaches by its first
        // arc: no route. The plain search makes more ways than 3 for each of the 256 arcs (the
        // ways at a node differ by the nodes passed), so the pair is searched with the bounds.
        let exits: Vec<(u32, u32, f64, u32)> = (1..16).map(|node| (node, 17, 1.0, 0)).collect();
        let (graph, cost, group) = mesh(16, &exits);
        let routes = distinct_routes(&graph, &cost, &group, &[16], &[17], 3, 1).unwrap();
        assert_eq!(routes.routes_per_pair, [0]);
    }

    #[test]
    fn the_routes_through_a_mesh_of_groups_cost_what_they_cost_by_hand() {
        // The destination is entered from node 0 for nothing by an arc that reaches group 0 again
        // (no route), and from node 1 for 100. By hand: the origin, 0, 1 and on costs 1 + 1 + 100;
        // by one more node of the mesh in between, 103. Every way through the mesh is within 1 of
        // the destination by the arc from node 0, so the plain bound holds none of them back and
        // the pair is searched with the bounds.
        let (graph, cost, group) = mesh(16, &[(0, 17, 0.0, 0), (1, 17, 100.0, NO_GROUP)]);
        let routes = distinct_routes(&graph, &cost, &group, &[16], &[17], 3, 1).unwrap();
        assert_eq!(routes.cost, [102.0, 103.0, 103.0]);
    }

    #[test]
    fn the_costs_to_go_without_a_group_are_those_of_each_pairs_own_destination() {
        // Two destinations in one call, both searched with the bounds. Each is entered from node 0
        // for nothing by an arc that reaches group 0 again (no route): node 17 also from node 1
        // for 100, node 18 from node 2 for 50. By hand, as above: 1 + 1 + 100 and one node more
        // in between; 1 + 1 + 50 and one node more. The trees of the first destination say that
        // only node 1 leads on, which is wrong for the second.
        let exits =
            [(0, 17, 0.0, 0), (1, 17, 100.0, NO_GROUP), (0, 18, 0.0, 0), (2, 18, 50.0, NO_GROUP)];
        let (graph, cost, group) = mesh(16, &exits);
        let routes = distinct_routes(&graph, &cost, &group, &[16, 16], &[17, 18], 3, 1).unwrap();
        assert_eq!(routes.cost, [102.0, 103.0, 103.0, 52.0, 53.0, 53.0]);
    }

    /// A graph of 5 to 8 nodes and 10 to 25 arcs with costs of 1 to 6, from the numbers of `seed`.
    fn small_graph(numbers: &mut Numbers) -> (Graph, Vec<f64>) {
        let n = 5 + numbers.below(4);
        let n_arcs = 10 + numbers.below(16);
        let from: Vec<u32> = (0..n_arcs).map(|_| numbers.below(n)).collect();
        let to: Vec<u32> = (0..n_arcs).map(|_| numbers.below(n)).collect();
        let cost: Vec<f64> = (0..n_arcs).map(|_| f64::from(1 + numbers.below(6))).collect();
        (Graph::new(n as usize, from, to, vec![true; n as usize]).unwrap(), cost)
    }

    /// A small generator of numbers that look random (a linear congruential generator).
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            u32::try_from((self.0 >> 33) % u64::from(n)).unwrap()
        }
    }

    fn to_go(graph: &Graph, cost: &[f64], destination: u32) -> Vec<f64> {
        let mut tree = Tree::new(graph.n_nodes());
        tree.grow(graph, cost, destination, Direction::Backward);
        tree.cost.clone()
    }

    /// The costs of all routes from `at` to `destination` that pass no node in `nodes` again and
    /// reach no group in `groups` again, by trying every arc: the brute force of the tests.
    fn every_route(
        (graph, cost, group): (&Graph, &[f64], &[u32]),
        (at, destination): (u32, u32),
        so_far: f64,
        (nodes, groups): (&mut Vec<u32>, &mut Vec<u32>),
        costs: &mut Vec<f64>,
    ) {
        if at == destination {
            costs.push(so_far);
            return;
        }
        for &arc in graph.out_arcs(at) {
            let (onto, its) = (graph.to(arc), group[arc as usize]);
            if nodes.contains(&onto) || groups.contains(&its) {
                continue;
            }
            nodes.push(onto);
            groups.push(its);
            let there = so_far + cost[arc as usize];
            every_route((graph, cost, group), (onto, destination), there, (nodes, groups), costs);
            nodes.pop();
            groups.pop();
        }
    }

    #[test]
    fn the_search_with_bounds_finds_the_cheapest_routes_of_a_brute_force() {
        // 300 small graphs in which every arc reaches the group of the node it leads to (three or
        // four groups), from node 0 to the last node, 1 to 4 routes asked.
        let mut numbers = Numbers(11);
        for _ in 0..300 {
            let (graph, cost) = small_graph(&mut numbers);
            let n_groups = 3 + numbers.below(2);
            let of_node: Vec<u32> = (0..graph.n_nodes()).map(|_| numbers.below(n_groups)).collect();
            let group: Vec<u32> = (0..graph.n_arcs())
                .map(|arc| of_node[graph.to(u32::try_from(arc).unwrap()) as usize])
                .collect();
            let (origin, destination) = (0, u32::try_from(graph.n_nodes()).unwrap() - 1);
            let k = 1 + numbers.below(4) as usize;
            let mut expected = Vec::new();
            let ends = (origin, destination);
            let passed = (&mut vec![origin], &mut Vec::new());
            every_route((&graph, &cost, &group), ends, 0.0, passed, &mut expected);
            expected.sort_by(f64::total_cmp);
            expected.truncate(k);
            let to_go = to_go(&graph, &cost, destination);
            let (cost, arc_group, to_go) = (&cost[..], &group[..], &to_go[..]);
            let pair = Pair { graph: &graph, cost, arc_group, to_go, origin, destination, k };
            let found: Vec<f64> =
                pair.bounded(&mut Without::new()).into_iter().map(|route| route.0).collect();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn the_bounds_by_group_change_no_route_of_the_plain_search() {
        // 2 000 small graphs with groups given to the arcs at random (some reach none), where the
        // plain search may itself miss a route: with the bounds, the same routes by the same arcs.
        let mut numbers = Numbers(5);
        for _ in 0..2000 {
            let (graph, cost) = small_graph(&mut numbers);
            let group: Vec<u32> = (0..graph.n_arcs())
                .map(|_| [0, 1, 2, 3, NO_GROUP, NO_GROUP][numbers.below(6) as usize])
                .collect();
            let (origin, destination) = (0, u32::try_from(graph.n_nodes()).unwrap() - 1);
            let k = 1 + numbers.below(4) as usize;
            let to_go = to_go(&graph, &cost, destination);
            let (cost, arc_group, to_go) = (&cost[..], &group[..], &to_go[..]);
            let pair = Pair { graph: &graph, cost, arc_group, to_go, origin, destination, k };
            let plain = pair.search(None, false, f64::INFINITY, usize::MAX).unwrap();
            assert_eq!(pair.bounded(&mut Without::new()), plain);
        }
    }

    #[test]
    fn a_search_under_a_limit_below_the_kth_cost_ends_with_fewer_routes() {
        // The diamond's routes cost 4, 5 and 8: under a limit of 6 the third is not found, which
        // tells `bounded` to search again without a limit.
        let (graph, cost) = diamond(vec![true; 4]);
        let to_go = to_go(&graph, &cost, 3);
        let (cost, arc_group, to_go) = (&cost[..], &[NO_GROUP; 5][..], &to_go[..]);
        let pair = Pair { graph: &graph, cost, arc_group, to_go, origin: 0, destination: 3, k: 3 };
        let found = pair.search(Some(&mut Without::new()), false, 6.0, usize::MAX).unwrap();
        assert_eq!(found.iter().map(|route| route.0).collect::<Vec<f64>>(), [4.0, 5.0]);
    }

    #[test]
    fn the_search_with_bounds_goes_on_without_a_limit_when_the_limit_left_it_short() {
        // Nodes 0 to 4, from 0 to 1, three routes asked. Arcs (cost, group): 0: 3->2 (1), 1: 0->2
        // (0, group 1), 2: 2->3 (2), 3: 0->4 (1), 4: 0->3 (0, group 1), 5: 4->2 (1, group 1),
        // 6: 4->2 (2), 7: 3->4 (0), 8: 3->1 (1, group 0). The four routes by hand: arcs 4, 8 cost
        // 1; arcs 1, 2, 8 cost 3; arcs 3, 5, 2, 8 cost 5; arcs 3, 6, 2, 8 cost 6. So three routes
        // are found, the first two at 1 and 3.
        //
        // The third cost is not asserted. This graph is not one of stops: of the ways at node 2
        // that have reached group 1, one has passed node 3 and cannot go on, and under the count
        // it shuts out the way by arcs 3, 5. The plain search therefore gives 6 for the third
        // route where 5 is right, as the head of this file says it can on such a graph. The search
        // ordered by the sharper costs finds 5, so the search under that limit ends with two
        // routes, and the third comes only from the search without a limit.
        let from = vec![3, 0, 2, 0, 0, 4, 4, 3, 3];
        let to = vec![2, 2, 3, 4, 3, 2, 2, 4, 1];
        let cost = [1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0];
        let group = [NO_GROUP, 1, NO_GROUP, NO_GROUP, 1, 1, NO_GROUP, NO_GROUP, 0];
        let graph = Graph::new(5, from, to, vec![true; 5]).unwrap();
        let to_go = to_go(&graph, &cost, 1);
        let (cost, arc_group, to_go) = (&cost[..], &group[..], &to_go[..]);
        let pair = Pair { graph: &graph, cost, arc_group, to_go, origin: 0, destination: 1, k: 3 };
        let found: Vec<f64> =
            pair.bounded(&mut Without::new()).into_iter().map(|route| route.0).collect();
        assert_eq!((found.len(), &found[..2]), (3, &[1.0, 3.0][..]));
    }
}
