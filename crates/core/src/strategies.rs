//! Optimal strategies on a transit network given by frequencies (Spiess and Florian 1989).
//!
//! A traveller does not choose one route but a strategy: at each node where vehicles are waited
//! for, a set of attractive arcs, of which the first to be served is taken. Its expected cost to
//! the destination, u, is the least over all strategies:
//!
//! - at a plain node, u = the least of (arc cost + u at the arc's end) over its arcs;
//! - at a waiting node, u = (wait + sum of f * (arc cost + u at its end)) / sum of f over its
//!   attractive arcs, f an arc's frequency and `wait` the node's waiting constant (with 0.5 and
//!   frequencies per minute: half the combined headway). An arc is attractive when taking it in
//!   lowers u: the arcs are tried in rising (arc cost + u at its end) while that is below u.
//!
//! One backward pass per destination finds u at every node; one forward pass then sends the
//! flows: a plain node all on its best arc, a waiting node split over its attractive arcs in
//! proportion to their frequencies.
//!
//! Ties. Whether an arc whose (arc cost + u at its end) equals the node's u is attractive
//! changes no cost and hangs on the last digit of a sum. So after the backward pass the set of
//! each waiting node is widened (`Strategy::widen`): an arc joins it when its (arc cost + u at
//! its end) is below (1 + `tolerance`) times the node's u, unless its traveller would wait
//! next at that node again or at a waiting node no nearer the destination. The costs returned
//! are then the expected costs of the strategy the flows follow, at or above the least. With a
//! tolerance of 0 no arc joins.
//!
//! The expected value of any other quantity of a journey (a part of its cost: minutes in
//! vehicles, minutes waited, transfers) follows the same rule along the strategy found, each
//! with its own value per arc and per node: a second backward pass carries those `extras`
//! through the same attractive sets, never deciding them anew.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::graph::Graph;
use crate::{Error, Result, map_blocks};

/// The number of destinations in a block: fixed, so that sums do not depend on the threads.
const BLOCK: usize = 8;
/// The mark of a node with no best arc.
const NO_ARC: u32 = u32::MAX;

/// What waits in the heap: a node whose cost may be final, or an arc to try, by its value.
#[derive(Clone, Copy)]
struct Event {
    value: f64,
    /// 0: a node, whose cost becomes final if it still is `value`. 1: an arc, to be tried.
    kind: u8,
    index: u32,
}

impl Ord for Event {
    /// The smallest (value, kind, index) is the greatest event: `BinaryHeap` pops the greatest.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .value
            .total_cmp(&self.value)
            .then_with(|| other.kind.cmp(&self.kind))
            .then_with(|| other.index.cmp(&self.index))
    }
}

impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Event {}

/// The network of a call: its arcs' costs and frequencies and its nodes' waiting constants.
struct Network<'a> {
    graph: &'a Graph,
    cost: &'a [f64],
    frequency: &'a [f64],
    wait: &'a [f64],
    /// Whether vehicles are waited for at a node: its arcs have a frequency.
    waiting: Vec<bool>,
}

/// The extras of a call, each a value per arc and a value per node, laid out arc by arc and node
/// by node (the `count` values of arc a at a * count, those of node i at i * count).
struct Extras {
    count: usize,
    arc: Vec<f64>,
    node: Vec<f64>,
}

impl Extras {
    /// The extras interleaved from one array per extra: per arc, and per node.
    fn new(extras: &[&[f64]], extra_waits: &[&[f64]]) -> Self {
        let interleave = |arrays: &[&[f64]]| -> Vec<f64> {
            let n = arrays.first().map_or(0, |array| array.len());
            (0..n).flat_map(|i| arrays.iter().map(move |array| array[i])).collect()
        };
        Self { count: extras.len(), arc: interleave(extras), node: interleave(extra_waits) }
    }
}

/// The strategy to one destination and the memory it is found in, reused between destinations.
struct Strategy {
    /// The expected cost from each node to the destination; infinite where there is no way.
    cost: Vec<f64>,
    /// At a waiting node: the wait plus the sum of f * (arc cost + cost at its end), and the
    /// sum of f, over its attractive arcs.
    weighted: Vec<f64>,
    frequency: Vec<f64>,
    /// At a plain node: its best arc.
    best: Vec<u32>,
    is_final: Vec<bool>,
    /// Whether an arc is attractive, and the list of those that are (to clear them again).
    attractive: Vec<bool>,
    attractive_arcs: Vec<u32>,
    /// The nodes in the order their costs became final: the destination first, costs rising.
    /// Once a set is widened: each node after the end of every arc it sends flow on.
    order: Vec<u32>,
    /// Where a traveller at a node waits next: the place in `order` (as `find` leaves it) of the
    /// node itself when it is a waiting node, else of the first one down its best arcs (0, the
    /// destination, when there is none).
    stop: Vec<u32>,
    /// Whether the node's cost is no longer the least: its set is widened, or one further on is.
    changed: Vec<bool>,
    volume: Vec<f64>,
    heap: BinaryHeap<Event>,
    /// The expected value of each extra from each node to the destination, node by node.
    along: Vec<f64>,
    /// A waiting node's sum of f * (extra on the arc + extra at its end), per extra.
    sum: Vec<f64>,
}

impl Strategy {
    fn new(n_nodes: usize, n_arcs: usize, n_extras: usize) -> Self {
        Self {
            cost: vec![f64::INFINITY; n_nodes],
            weighted: vec![0.0; n_nodes],
            frequency: vec![0.0; n_nodes],
            best: vec![NO_ARC; n_nodes],
            is_final: vec![false; n_nodes],
            attractive: vec![false; n_arcs],
            attractive_arcs: Vec::new(),
            order: Vec::with_capacity(n_nodes),
            stop: vec![0; n_nodes],
            changed: vec![false; n_nodes],
            volume: vec![0.0; n_nodes],
            heap: BinaryHeap::new(),
            along: vec![f64::NAN; n_nodes * n_extras],
            sum: vec![0.0; n_extras],
        }
    }

    /// The backward pass: the expected cost from every node to `destination`.
    ///
    /// Arcs are tried in rising (arc cost + final cost at the arc's end). A node's cost is
    /// final once the next arc to try is not below it: no arc can lower it any more.
    fn find(&mut self, net: &Network, destination: u32) {
        self.cost.fill(f64::INFINITY);
        self.frequency.fill(0.0);
        self.best.fill(NO_ARC);
        self.is_final.fill(false);
        for &arc in &self.attractive_arcs {
            self.attractive[arc as usize] = false;
        }
        self.attractive_arcs.clear();
        self.order.clear();
        self.heap.clear();
        self.cost[destination as usize] = 0.0;
        self.heap.push(Event { value: 0.0, kind: 0, index: destination });
        while let Some(event) = self.heap.pop() {
            if event.kind == 0 {
                let node = event.index;
                if self.is_final[node as usize] || event.value > self.cost[node as usize] {
                    continue; // already final, or an older and dearer cost of this node
                }
                self.is_final[node as usize] = true;
                self.order.push(node);
                for &arc in net.graph.in_arcs(node) {
                    let from = net.graph.from(arc);
                    if net.cost[arc as usize].is_finite() && !self.is_final[from as usize] {
                        let value = self.cost[node as usize] + net.cost[arc as usize];
                        self.heap.push(Event { value, kind: 1, index: arc });
                    }
                }
            } else {
                let arc = event.index;
                let node = net.graph.from(arc) as usize;
                if self.is_final[node] || event.value >= self.cost[node] {
                    continue; // taking this arc in would not lower the node's cost
                }
                if net.waiting[node] {
                    if self.frequency[node] == 0.0 {
                        self.weighted[node] = net.wait[node];
                    }
                    self.weighted[node] += net.frequency[arc as usize] * event.value;
                    self.frequency[node] += net.frequency[arc as usize];
                    self.cost[node] = self.weighted[node] / self.frequency[node];
                    self.attractive[arc as usize] = true;
                    self.attractive_arcs.push(arc);
                } else {
                    self.cost[node] = event.value;
                    self.best[node] = arc;
                }
                self.heap.push(Event {
                    value: self.cost[node],
                    kind: 0,
                    index: net.graph.from(arc),
                });
            }
        }
    }

    /// The tie rule, after `find`: at a waiting node i, an arc a to j that is not attractive
    /// joins the set when its value is within the tolerance of the node's least cost,
    /// u_j + c_a < (1 + `tolerance`) * u_i (u the least costs of `find`), and the waiting node
    /// its traveller comes to next (j itself, or the first down the best arcs from j) became
    /// final before i did: it is not i (a loop) and it is nearer the destination than i. A
    /// plain node keeps its one best arc. With a tolerance of 0 this is the paper's test, u_j +
    /// c_a < u_i, which `find` has made of every arc: no arc joins and nothing changes.
    ///
    /// The least costs decide, not the costs after widening: those of the nodes an arc leads to
    /// are not known before the node's own, since an arc that joins may lead to a dearer node.
    ///
    /// No cycle: call s(k) the place in `find`'s order of the waiting node that k leads to (k's
    /// own when it waits; 0, the destination's, when it leads to none). A plain node's best arc
    /// keeps s and lowers the node's own place; an attractive arc of a waiting node, old or new,
    /// lowers s. So (s, place) falls along every arc that carries flow, and `order`, sorted by
    /// it, has each node after the ends of its arcs: `send` and `carry` take the nodes so, and
    /// every node passes on all it receives (the shares of a waiting node sum to 1).
    ///
    /// The costs of the nodes whose strategy changed (a wider set, or a changed node further on)
    /// are then found again along the new order by the same two formulas: the expected cost of
    /// what the flows do, below (1 + `tolerance`) times the least per waiting node on the way.
    /// Every other node keeps its cost to the last bit.
    fn widen(&mut self, net: &Network, tolerance: f64) {
        self.changed.fill(false);
        for (place, &node) in (0u32..).zip(&self.order) {
            let i = node as usize;
            let own = place == 0 || net.waiting[i];
            self.stop[i] = if own { place } else { self.stop[net.graph.to(self.best[i]) as usize] };
        }
        let mut widened = false;
        for &node in self.order.iter().skip(1).filter(|&&node| net.waiting[node as usize]) {
            let i = node as usize;
            let limit = self.cost[i] * (1.0 + tolerance);
            for &arc in net.graph.out_arcs(node) {
                let (a, j) = (arc as usize, net.graph.to(arc) as usize);
                // A node without a way has an infinite cost, above every limit.
                if !self.attractive[a]
                    && self.cost[j] + net.cost[a] < limit
                    && self.stop[j] < self.stop[i]
                {
                    self.attractive[a] = true;
                    self.attractive_arcs.push(arc);
                    self.frequency[i] += net.frequency[a];
                    (self.changed[i], widened) = (true, true);
                }
            }
        }
        if !widened {
            return;
        }
        self.order.sort_by_key(|&node| self.stop[node as usize]); // stable: places kept within
        for &node in self.order.iter().skip(1) {
            let i = node as usize;
            if net.waiting[i] {
                let arcs = || {
                    net.graph.out_arcs(node).iter().filter(|&&arc| self.attractive[arc as usize])
                };
                if self.changed[i] || arcs().any(|&arc| self.changed[net.graph.to(arc) as usize]) {
                    let value = |&arc: &u32| {
                        let end = self.cost[net.graph.to(arc) as usize];
                        net.frequency[arc as usize] * (end + net.cost[arc as usize])
                    };
                    self.cost[i] =
                        (net.wait[i] + arcs().map(value).sum::<f64>()) / self.frequency[i];
                    self.changed[i] = true;
                }
            } else if self.changed[net.graph.to(self.best[i]) as usize] {
                let arc = self.best[i];
                self.cost[i] = self.cost[net.graph.to(arc) as usize] + net.cost[arc as usize];
                self.changed[i] = true;
            }
        }
    }

    /// The forward pass: the flows of `rows` (origin, flow) sent down the strategy, added to
    /// `arc_volume`. Nodes are taken from the last of `order` to the first, so a node has all its
    /// flow when its turn comes.
    fn send(&mut self, net: &Network, rows: &[(u32, f64)], arc_volume: &mut [f64]) {
        self.volume.fill(0.0);
        for &(origin, flow) in rows {
            if self.cost[origin as usize].is_finite() {
                self.volume[origin as usize] += flow;
            }
        }
        for &node in self.order.iter().skip(1).rev() {
            let volume = self.volume[node as usize];
            if volume == 0.0 {
                continue;
            }
            if net.waiting[node as usize] {
                for &arc in net.graph.out_arcs(node) {
                    if self.attractive[arc as usize] {
                        let share = net.frequency[arc as usize] / self.frequency[node as usize];
                        arc_volume[arc as usize] += volume * share;
                        self.volume[net.graph.to(arc) as usize] += volume * share;
                    }
                }
            } else {
                let arc = self.best[node as usize];
                arc_volume[arc as usize] += volume;
                self.volume[net.graph.to(arc) as usize] += volume;
            }
        }
    }

    /// The second backward pass: the expected value of each extra from every node to the
    /// destination, along the strategy `find` found (its best arcs and attractive sets).
    ///
    /// At a plain node it is the extra on its best arc plus the extra at the arc's end; at a
    /// waiting node, (the node's extra + sum of f * (extra on the arc + extra at its end)) / sum
    /// of f over its attractive arcs, as its cost is. Nodes are taken in `order`, so the end of
    /// every arc of the strategy comes first. Not a number where the destination is not reached;
    /// zero at the destination.
    fn carry(&mut self, net: &Network, extras: &Extras) {
        let k = extras.count;
        if k == 0 {
            return;
        }
        self.along.fill(f64::NAN);
        let destination = self.order[0] as usize;
        self.along[destination * k..(destination + 1) * k].fill(0.0);
        for &node in self.order.iter().skip(1) {
            let i = node as usize;
            if net.waiting[i] {
                self.sum.copy_from_slice(&extras.node[i * k..(i + 1) * k]);
                for &arc in net.graph.out_arcs(node) {
                    if self.attractive[arc as usize] {
                        let f = net.frequency[arc as usize];
                        let (a, j) = (arc as usize * k, net.graph.to(arc) as usize * k);
                        for (p, sum) in self.sum.iter_mut().enumerate() {
                            *sum += f * (extras.arc[a + p] + self.along[j + p]);
                        }
                    }
                }
                for (p, sum) in self.sum.iter().enumerate() {
                    self.along[i * k + p] = sum / self.frequency[i];
                }
            } else {
                let arc = self.best[i];
                let (a, j) = (arc as usize * k, net.graph.to(arc) as usize * k);
                for p in 0..k {
                    self.along[i * k + p] = extras.arc[a + p] + self.along[j + p];
                }
            }
        }
    }
}

/// Refuses arrays of the wrong length or with values a strategy cannot be found on, and says
/// which nodes are waiting nodes.
fn check(graph: &Graph, cost: &[f64], frequency: &[f64], wait: &[f64]) -> Result<Vec<bool>> {
    if cost.len() != graph.n_arcs() || frequency.len() != graph.n_arcs() {
        return Err(Error::new(format!(
            "arc_cost has {} values and arc_frequency {} for {} arcs",
            cost.len(),
            frequency.len(),
            graph.n_arcs()
        )));
    }
    if wait.len() != graph.n_nodes() {
        return Err(Error::new(format!(
            "node_wait has {} values for {} nodes",
            wait.len(),
            graph.n_nodes()
        )));
    }
    if let Some(arc) = cost.iter().position(|c| c.is_nan() || *c < 0.0) {
        return Err(Error::new(format!(
            "arc_cost[{arc}] is {}: a cost is zero or more, or infinite",
            cost[arc]
        )));
    }
    if let Some(arc) = frequency.iter().position(|f| f.is_nan() || *f <= 0.0) {
        return Err(Error::new(format!(
            "arc_frequency[{arc}] is {}: a frequency is above zero, or infinite for an arc without waiting",
            frequency[arc]
        )));
    }
    if let Some(node) = wait.iter().position(|w| !w.is_finite() || *w < 0.0) {
        return Err(Error::new(format!("node_wait[{node}] is {}", wait[node])));
    }
    let mut waiting = vec![false; graph.n_nodes()];
    let mut plain = vec![false; graph.n_nodes()];
    for (arc, (&c, &f)) in (0u32..).zip(cost.iter().zip(frequency)) {
        if c.is_finite() {
            let node = graph.from(arc) as usize;
            if f.is_finite() { waiting[node] = true } else { plain[node] = true }
        }
    }
    match (0..graph.n_nodes()).find(|&node| waiting[node] && plain[node]) {
        Some(node) => Err(Error::new(format!(
            "node {node} has arcs with a frequency and arcs without: a node is a waiting node or a plain node"
        ))),
        None => Ok(waiting),
    }
}

/// The optimal strategy of every pair: the volume on every arc and each pair's expected cost.
///
/// An arc has a cost and a frequency per unit of time, infinite when nothing is waited for; an
/// arc of infinite cost does not exist for the call. A node is a waiting node (its arcs all
/// have a frequency) or a plain node (none has). `node_wait` is the waiting constant of each
/// waiting node. `tolerance` is the tie rule's: at a waiting node an arc whose (cost + least
/// expected cost at its end) is below (1 + `tolerance`) times the node's least expected cost is
/// attractive too, unless it leads back to the node or on to a waiting node no nearer the
/// destination; the expected costs returned are those of the strategies so widened (0: those
/// of least expected cost). A pair without a way has an infinite expected cost and sends
/// nothing; a pair from a node to itself costs zero.
///
/// # Errors
/// When an array has the wrong length, a node does not exist, a cost, frequency, wait, flow or
/// the tolerance is out of its range, a node mixes arcs with and without a frequency, or the
/// threads cannot be started.
#[allow(clippy::too_many_arguments)]
pub fn strategies(
    graph: &Graph,
    arc_cost: &[f64],
    arc_frequency: &[f64],
    node_wait: &[f64],
    tolerance: f64,
    od_origin: &[u32],
    od_destination: &[u32],
    od_flow: &[f64],
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (arc_volume, expected_cost, _) = strategies_with_extras(
        graph,
        arc_cost,
        arc_frequency,
        node_wait,
        tolerance,
        od_origin,
        od_destination,
        od_flow,
        &[],
        &[],
        threads,
    )?;
    Ok((arc_volume, expected_cost))
}

/// Refuses pairs of different lengths, of a node the graph lacks, or with a flow out of range.
fn check_pairs(graph: &Graph, origin: &[u32], destination: &[u32], flow: &[f64]) -> Result<()> {
    if origin.len() != destination.len() || origin.len() != flow.len() {
        return Err(Error::new(format!(
            "od_origin, od_destination and od_flow have {}, {} and {} rows",
            origin.len(),
            destination.len(),
            flow.len()
        )));
    }
    for (name, nodes) in [("od_origin", origin), ("od_destination", destination)] {
        if let Some(row) = nodes.iter().position(|&node| node as usize >= graph.n_nodes()) {
            return Err(Error::new(format!(
                "{name}[{row}] is node {}, and there are {} nodes",
                nodes[row],
                graph.n_nodes()
            )));
        }
    }
    if let Some(row) = flow.iter().position(|flow| !flow.is_finite() || *flow < 0.0) {
        return Err(Error::new(format!("od_flow[{row}] is {}: a flow is zero or more", flow[row])));
    }
    Ok(())
}

/// Refuses extras of the wrong number or length: for each, one value per arc and one per node.
fn check_extras(graph: &Graph, extras: &[&[f64]], extra_waits: &[&[f64]]) -> Result<()> {
    if extras.len() != extra_waits.len() {
        return Err(Error::new(format!(
            "{} extras and {} extra_waits: one of each per extra",
            extras.len(),
            extra_waits.len()
        )));
    }
    let sizes = [
        ("extras", extras, graph.n_arcs(), "arcs"),
        ("extra_waits", extra_waits, graph.n_nodes(), "nodes"),
    ];
    for (name, arrays, n, of) in sizes {
        if let Some(extra) = arrays.iter().position(|array| array.len() != n) {
            let values = arrays[extra].len();
            return Err(Error::new(format!("{name}[{extra}] has {values} values for {n} {of}")));
        }
    }
    Ok(())
}

/// What [`strategies_with_extras`] returns: the volume on every arc, each pair's expected cost, and
/// for each extra its expected value per pair.
pub type WithExtras = (Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

/// As [`strategies`], and also each pair's expected value of every extra along its strategy.
///
/// An extra is a quantity of a journey other than its cost, given by a value on each arc (in
/// `extras`) and a value at each node (in `extra_waits`), the latter taken at a waiting node as
/// its waiting constant is: divided by the sum of the frequencies of its attractive arcs.
/// Its expected value follows the cost's rule along the strategy found for the cost (the same
/// best arcs and attractive sets). Returns one array per extra, a value per pair: not a number
/// for a pair without a way, zero for a pair from a node to itself.
///
/// # Errors
/// As [`strategies`], and when the extras are not one array per arc and one per node each.
#[allow(clippy::too_many_arguments)]
pub fn strategies_with_extras(
    graph: &Graph,
    arc_cost: &[f64],
    arc_frequency: &[f64],
    node_wait: &[f64],
    tolerance: f64,
    od_origin: &[u32],
    od_destination: &[u32],
    od_flow: &[f64],
    extras: &[&[f64]],
    extra_waits: &[&[f64]],
    threads: usize,
) -> Result<WithExtras> {
    let waiting = check(graph, arc_cost, arc_frequency, node_wait)?;
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        return Err(Error::new(format!("tolerance is {tolerance}: it is zero or more")));
    }
    check_pairs(graph, od_origin, od_destination, od_flow)?;
    check_extras(graph, extras, extra_waits)?;
    let net = Network { graph, cost: arc_cost, frequency: arc_frequency, wait: node_wait, waiting };
    let extras = Extras::new(extras, extra_waits);
    let k = extras.count;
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
        let mut strategy = Strategy::new(graph.n_nodes(), graph.n_arcs(), k);
        let mut block_volume = vec![0.0; graph.n_arcs()];
        let (mut block_cost, mut block_extras) = (Vec::new(), Vec::new());
        for (destination, rows) in block {
            strategy.find(&net, *destination);
            strategy.widen(&net, tolerance);
            let flows: Vec<(u32, f64)> =
                rows.iter().map(|&row| (od_origin[row], od_flow[row])).collect();
            strategy.send(&net, &flows, &mut block_volume);
            strategy.carry(&net, &extras);
            for &row in rows {
                let origin = od_origin[row] as usize;
                block_cost.push((row, strategy.cost[origin]));
                block_extras.extend_from_slice(&strategy.along[origin * k..(origin + 1) * k]);
            }
        }
        (block_volume, block_cost, block_extras)
    })?;
    let mut arc_volume = vec![0.0; graph.n_arcs()];
    let mut expected_cost = vec![f64::INFINITY; od_origin.len()];
    let mut expected_extras = vec![vec![f64::NAN; od_origin.len()]; k];
    for (block_volume, block_cost, block_extras) in blocks {
        for (total, volume) in arc_volume.iter_mut().zip(&block_volume) {
            *total += volume;
        }
        for (entry, (row, cost)) in block_cost.into_iter().enumerate() {
            expected_cost[row] = cost;
            for (p, expected) in expected_extras.iter_mut().enumerate() {
                expected[row] = block_extras[entry * k + p];
            }
        }
    }
    Ok((arc_volume, expected_cost, expected_extras))
}

#[cfg(test)]
mod tests {
    use super::{strategies, strategies_with_extras};
    use crate::graph::Graph;

    const NONE: f64 = f64::INFINITY;

    fn near(found: f64, expected: f64) -> bool {
        (found - expected).abs() <= 1e-12 * expected.abs().max(1.0)
    }

    /// The network of Spiess and Florian (1989): stops O, X, Y, D and four lines with headways of
    /// 12, 12, 30 and 6 min: line 1 from O to D in 25 min; line 2 from O to X in 7 and on to Y in
    /// 6; line 3 from X to Y in 4 and on to D in 4; line 4 from Y to D in 10. The wait at a stop
    /// is half the combined headway: a waiting constant of 0.5.
    ///
    /// Nodes: 0 O, 1 X, 2 Y, 3 D (stops); 4, 5 line 1 at O, D; 6, 7, 8 line 2 at O, X, Y;
    /// 9, 10, 11 line 3 at X, Y, D; 12, 13 line 4 at Y, D.
    /// Arcs 0 to 5 board (stop to line, with the line's frequency); 6 to 11 ride (line node to
    /// the next, with its time); 12 to 17 alight (line to stop, free).
    fn paper() -> (Graph, Vec<f64>, Vec<f64>, Vec<f64>) {
        let board = [(0, 4, 12.0), (0, 6, 12.0), (1, 7, 12.0), (1, 9, 30.0), (2, 10, 30.0)];
        let board_4 = (2, 12, 6.0);
        let ride =
            [(4, 5, 25.0), (6, 7, 7.0), (7, 8, 6.0), (9, 10, 4.0), (10, 11, 4.0), (12, 13, 10.0)];
        let alight = [(5, 3), (7, 1), (8, 2), (10, 2), (11, 3), (13, 3)];
        let (mut from, mut to, mut cost, mut frequency) = (vec![], vec![], vec![], vec![]);
        for (a, b, headway) in board.into_iter().chain([board_4]) {
            from.push(a);
            to.push(b);
            cost.push(0.0);
            frequency.push(1.0 / headway);
        }
        for (a, b, minutes) in ride {
            from.push(a);
            to.push(b);
            cost.push(minutes);
            frequency.push(NONE);
        }
        for (a, b) in alight {
            from.push(a);
            to.push(b);
            cost.push(0.0);
            frequency.push(NONE);
        }
        let graph = Graph::new(14, from, to, vec![true; 14]).unwrap();
        let mut wait = vec![0.0; 14];
        wait[..4].fill(0.5);
        (graph, cost, frequency, wait)
    }

    #[test]
    fn the_papers_expected_times_are_27_75_from_o_and_11_5_from_y() {
        let (graph, cost, frequency, wait) = paper();
        // From O, from Y, and from line 2's node at X (a rider already on line 2 at X).
        let (_, expected) =
            strategies(&graph, &cost, &frequency, &wait, 0.0, &[0, 2, 7], &[3, 3, 3], &[1.0; 3], 1)
                .unwrap();
        assert!(near(expected[0], 27.75), "from O: {}", expected[0]);
        assert!(near(expected[1], 11.5), "from Y: {}", expected[1]);
        assert!(near(expected[2], 17.5), "on line 2 at X: {}", expected[2]);
    }

    #[test]
    fn the_papers_line_volumes_per_traveller() {
        // Per traveller from O: half on line 1; half on line 2 on both its segments; none on line
        // 3 from X to Y; a twelfth on line 3 from Y to D; five twelfths on line 4.
        let (graph, cost, frequency, wait) = paper();
        let (volume, _) =
            strategies(&graph, &cost, &frequency, &wait, 0.0, &[0], &[3], &[1.0], 1).unwrap();
        // The riding arcs are 6 to 11: line 1; line 2 O-X, X-Y; line 3 X-Y, Y-D; line 4.
        let expected = [0.5, 0.5, 0.5, 0.0, 1.0 / 12.0, 5.0 / 12.0];
        for (arc, expected) in (6..12).zip(expected) {
            assert!(near(volume[arc], expected), "riding arc {arc}: {}", volume[arc]);
        }
    }

    /// Two lines from stop 0 to stop 1: a fast one (10 min, every 20 min) and a slow one (`slow`
    /// min, every 10 min). Waiting for the fast line alone costs 0.5 * 20 + 10 = 20 min. The slow
    /// line is attractive when it takes less than 20 min; the two together then cost
    /// (0.5 + 10 / 20 + slow / 10) / (1 / 20 + 1 / 10) min. Returns the arcs' volumes and the
    /// expected cost of 60 travellers from stop 0 to stop 1.
    fn two_lines(slow: f64) -> (Vec<f64>, Vec<f64>) {
        two_lines_at(slow, 0.0)
    }

    /// `two_lines` at a tolerance of the tie rule.
    fn two_lines_at(slow: f64, tolerance: f64) -> (Vec<f64>, Vec<f64>) {
        // Nodes: 0 and 1 the stops, 2 and 3 the fast line, 4 and 5 the slow line.
        let graph =
            Graph::new(6, vec![0, 0, 2, 4, 3, 5], vec![2, 4, 3, 5, 1, 1], vec![true; 6]).unwrap();
        let cost = [0.0, 0.0, 10.0, slow, 0.0, 0.0];
        let frequency = [1.0 / 20.0, 1.0 / 10.0, NONE, NONE, NONE, NONE];
        let wait = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        strategies(&graph, &cost, &frequency, &wait, tolerance, &[0], &[1], &[60.0], 1).unwrap()
    }

    #[test]
    fn a_slower_line_that_helps_is_taken_in() {
        // Slow line 16 min, below 20: both are attractive.
        // u = (0.5 + 10 / 20 + 16 / 10) / (3 / 20) = 2.6 * 20 / 3 = 17.333 min.
        // The 60 travellers split by frequency, 1 to 2: 20 on the fast line, 40 on the slow.
        let (volume, expected) = two_lines(16.0);
        assert!(near(expected[0], 52.0 / 3.0), "{}", expected[0]);
        assert!(near(volume[2], 20.0) && near(volume[3], 40.0), "{volume:?}");
    }

    #[test]
    fn a_slower_line_that_does_not_help_is_left_out() {
        // Slow line 25 min, above the 20 min of waiting for the fast line alone: not attractive.
        let (volume, expected) = two_lines(25.0);
        assert!(near(expected[0], 20.0), "{}", expected[0]);
        assert!(near(volume[2], 60.0) && volume[3] == 0.0, "{volume:?}");
    }

    #[test]
    fn two_lines_that_tie_exactly_share_the_travellers_by_their_frequencies() {
        // Slow line 20 min, as much as waiting for the fast line alone: taking it in changes no
        // cost, and within any tolerance above 0 it is attractive. The 60 travellers split by
        // frequency, 1 to 2: 20 on the fast line, 40 on the slow.
        let (volume, _) = two_lines_at(20.0, 0.01);
        assert!(near(volume[2], 20.0) && near(volume[3], 40.0), "{volume:?}");
    }

    #[test]
    fn a_line_within_the_tolerance_joins_and_the_cost_is_the_mean_over_both() {
        // Slow line 20.1 min, less than 1 % above the 20 min of the fast line alone: attractive.
        // u = (0.5 + 10 / 20 + 20.1 / 10) / (3 / 20) = 3.01 * 20 / 3 = 20.0667 min.
        let (_, expected) = two_lines_at(20.1, 0.01);
        assert!(near(expected[0], 60.2 / 3.0), "{}", expected[0]);
    }

    #[test]
    fn a_line_beyond_the_tolerance_does_not_join() {
        // Slow line 20.3 min, more than 1 % above 20 min: all 60 travellers on the fast line.
        let (volume, _) = two_lines_at(20.3, 0.01);
        assert!(near(volume[2], 60.0) && volume[3] == 0.0, "{volume:?}");
    }

    #[test]
    fn a_tolerance_below_zero_is_refused() {
        let graph = Graph::new(2, vec![0], vec![1], vec![true; 2]).unwrap();
        let run = |tolerance: f64| {
            strategies(&graph, &[1.0], &[0.1], &[0.5, 0.0], tolerance, &[0], &[1], &[1.0], 1)
        };
        assert!(run(0.0).is_ok() && run(-0.01).is_err() && run(f64::NAN).is_err());
    }

    /// Stops 0 to `stops` - 1 and lines of two calls (headway, from, to, riding minutes), boarded
    /// at the first and alighted at the second: line l has the nodes `stops` + 2 l and the next,
    /// and the arcs 3 l (board), 3 l + 1 (ride) and 3 l + 2 (alight). A wait is half the combined
    /// headway.
    fn shuttles(
        stops: u32,
        lines: &[(f64, u32, u32, f64)],
    ) -> (Graph, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut from, mut to, mut cost, mut frequency) = (vec![], vec![], vec![], vec![]);
        for (node, &(headway, a, b, minutes)) in (stops..).step_by(2).zip(lines) {
            let arcs = [
                (a, node, 0.0, 1.0 / headway),
                (node, node + 1, minutes, NONE),
                (node + 1, b, 0.0, NONE),
            ];
            for (i, j, c, f) in arcs {
                from.push(i);
                to.push(j);
                cost.push(c);
                frequency.push(f);
            }
        }
        let nodes = stops as usize + 2 * lines.len();
        let mut wait = vec![0.0; nodes];
        wait[..stops as usize].fill(0.5);
        (Graph::new(nodes, from, to, vec![true; nodes]).unwrap(), cost, frequency, wait)
    }

    /// Stops 0, 1 and 2. Line 0 from stop 0 to stop 1 (10 min, every 20 min): 20 min from stop 0.
    /// Line 1 from stop 0 to stop 2 (0.05 min, every 10 min), where line 2 leaves for stop `to`
    /// (`on` min, every `headway` min). Returns how many of 60 travellers from stop 0 to stop 1
    /// ride line 0, and line 1, at a tolerance of 1 %.
    fn by_another_stop(to: u32, on: f64, headway: f64) -> (f64, f64) {
        let lines = [(20.0, 0, 1, 10.0), (10.0, 0, 2, 0.05), (headway, 2, to, on)];
        let (graph, cost, frequency, wait) = shuttles(3, &lines);
        let (volume, _) =
            strategies(&graph, &cost, &frequency, &wait, 0.01, &[0], &[1], &[60.0], 1).unwrap();
        (volume[1], volume[4])
    }

    #[test]
    fn a_line_within_the_tolerance_on_to_a_stop_nearer_the_destination_joins() {
        // Line 2 to stop 1 in 9.98 min, every 20 min: stop 2 is 19.98 min from stop 1, nearer
        // than stop 0, and line 1 costs 20.03 min from stop 0, less than 1 % above 20. By
        // frequency, 1 to 2: 20 ride line 0 and 40 line 1.
        let (line_0, line_1) = by_another_stop(1, 9.98, 20.0);
        assert!(near(line_0, 20.0) && near(line_1, 40.0), "{line_0} {line_1}");
    }

    #[test]
    fn a_line_within_the_tolerance_on_to_a_stop_no_nearer_the_destination_does_not_join() {
        // Line 2 to stop 1 in 10.05 min, every 20 min: stop 2 is 20.05 min from stop 1, farther
        // than stop 0. Line 1 costs 20.1 min from stop 0, less than 1 % above 20, but leads to a
        // stop no nearer: all 60 ride line 0.
        let (line_0, line_1) = by_another_stop(1, 10.05, 20.0);
        assert!(near(line_0, 60.0) && line_1 == 0.0, "{line_0} {line_1}");
    }

    #[test]
    fn a_line_within_the_tolerance_that_leads_back_to_the_stop_does_not_join() {
        // Line 2 back to stop 0 in 0.05 min, every 0.1 min: stop 2 is 0.05 + 0.05 + 20 = 20.1 min
        // from stop 1, and line 1 costs 20.15 min from stop 0, less than 1 % above 20. Its
        // travellers would be back at stop 0: all 60 ride line 0.
        let (line_0, line_1) = by_another_stop(0, 0.05, 0.1);
        assert!(near(line_0, 60.0) && line_1 == 0.0, "{line_0} {line_1}");
    }

    #[test]
    fn a_stop_before_a_widened_stop_costs_what_its_travellers_pay_further_on() {
        // From stop 2 to stop 1: line 1 (10 min, every 20 min), 20 min alone, and line 2 (20.1
        // min, every 10 min), which joins at 1 %: (0.5 + 10 / 20 + 20.1 / 10) / (3 / 20) =
        // 20.0667 min. Stop 0 has line 0 alone to stop 2 (5 min, every 10 min), and its set is
        // not widened: a wait of 5 min, 5 min, and stop 2's 20.0667 min, 90.2 / 3 in all.
        let lines = [(10.0, 0, 2, 5.0), (20.0, 2, 1, 10.0), (10.0, 2, 1, 20.1)];
        let (graph, cost, frequency, wait) = shuttles(3, &lines);
        let (_, expected) =
            strategies(&graph, &cost, &frequency, &wait, 0.01, &[0], &[1], &[1.0], 1).unwrap();
        assert!(near(expected[0], 90.2 / 3.0), "{}", expected[0]);
    }

    #[test]
    fn the_volumes_with_widened_sets_are_the_same_at_1_2_and_8_threads() {
        // Four stops in a row; between neighbours, each way, a fast line (10 min, every 20 min)
        // and a slow one (20 min, every 10 min) that ties with waiting for the fast one alone:
        // at 1 % every stop's set is widened. Every one of the 28 nodes is a destination (four
        // blocks), ten pairs each.
        let lines: Vec<_> = [(0, 1), (1, 2), (2, 3), (1, 0), (2, 1), (3, 2)]
            .iter()
            .flat_map(|&(a, b)| [(20.0, a, b, 10.0), (10.0, a, b, 20.0)])
            .collect();
        let (graph, cost, frequency, wait) = shuttles(4, &lines);
        let origins: Vec<u32> = (0..280).map(|i| i % 28).collect();
        let destinations: Vec<u32> = (0..280).map(|i| (i * 5 + 3) % 28).collect();
        let flows: Vec<f64> = (0..280).map(|i| f64::from(i) / 7.0 + 0.3).collect();
        let run = |tolerance, threads| {
            let (volume, expected) = strategies(
                &graph,
                &cost,
                &frequency,
                &wait,
                tolerance,
                &origins,
                &destinations,
                &flows,
                threads,
            )
            .unwrap();
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
            (bits(&volume), bits(&expected))
        };
        let one = run(0.01, 1);
        assert!(one.0 != run(0.0, 1).0, "no set was widened");
        assert!(one == run(0.01, 2) && one == run(0.01, 8));
    }

    /// Four stops joined by ten lines of two calls, there and back, so that there are ways
    /// round, and a tolerance of 300 %, so that nearly every line is within it. Returns the
    /// graph and the volumes of one traveller from each of its 24 nodes to `destination`.
    fn ways_round(destination: u32) -> (Graph, Vec<f64>) {
        let pairs = [(0, 1, 5.0), (1, 2, 6.0), (2, 3, 7.0), (0, 2, 9.0), (1, 3, 12.0)];
        let lines: Vec<_> =
            pairs.iter().flat_map(|&(a, b, m)| [(10.0, a, b, m), (15.0, b, a, m)]).collect();
        let (graph, cost, frequency, wait) = shuttles(4, &lines);
        let origins: Vec<u32> = (0..24).collect();
        let found = strategies(
            &graph,
            &cost,
            &frequency,
            &wait,
            3.0,
            &origins,
            &[destination; 24],
            &[1.0; 24],
            1,
        );
        (graph, found.unwrap().0)
    }

    #[test]
    fn every_traveller_arrives_under_a_wide_tolerance() {
        // One traveller more leaves each node than comes to it, its own; the destination, where
        // the 23 others arrive, none leaves.
        for destination in 0..4 {
            let (graph, volume) = ways_round(destination);
            let sum = |arcs: &[u32]| arcs.iter().map(|&arc| volume[arc as usize]).sum::<f64>();
            for node in 0..24 {
                let leaving = sum(graph.out_arcs(node)) - sum(graph.in_arcs(node));
                let expected = if node == destination { -23.0 } else { 1.0 };
                assert!(near(leaving, expected), "to {destination}, node {node}: {leaving}");
            }
        }
    }

    #[test]
    fn the_arcs_with_flow_form_no_cycle_under_a_wide_tolerance() {
        // Taken away again and again, the arcs to a node that no arc with flow leaves: none is
        // left when there is no cycle.
        for destination in 0..4 {
            let (graph, volume) = ways_round(destination);
            let mut left: Vec<bool> = volume.iter().map(|&v| v > 0.0).collect();
            for _ in 0..24 {
                for arc in 0u32..30 {
                    let after =
                        graph.out_arcs(graph.to(arc)).iter().any(|&next| left[next as usize]);
                    left[arc as usize] &= after;
                }
            }
            assert!(!left.contains(&true), "to {destination}: {left:?}");
        }
    }

    #[test]
    fn a_pair_without_a_way_costs_infinity_and_sends_nothing() {
        let (graph, cost, frequency, wait) = paper();
        // From D back to O there is no line.
        let (volume, expected) =
            strategies(&graph, &cost, &frequency, &wait, 0.0, &[3], &[0], &[5.0], 1).unwrap();
        assert!(expected[0].is_infinite());
        assert!(volume.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_node_with_arcs_with_and_without_a_frequency_is_refused() {
        let graph = Graph::new(2, vec![0, 0], vec![1, 1], vec![true; 2]).unwrap();
        let mixed =
            strategies(&graph, &[1.0, 1.0], &[0.1, NONE], &[0.5, 0.0], 0.0, &[0], &[1], &[1.0], 1);
        assert!(mixed.is_err());
    }

    #[test]
    fn values_out_of_their_range_are_refused() {
        let graph = Graph::new(2, vec![0], vec![1], vec![true; 2]).unwrap();
        let run = |cost: f64, frequency: f64, wait: f64, flow: f64| {
            strategies(&graph, &[cost], &[frequency], &[wait, 0.0], 0.0, &[0], &[1], &[flow], 1)
        };
        assert!(run(1.0, 0.1, 0.5, 1.0).is_ok());
        assert!(run(-1.0, 0.1, 0.5, 1.0).is_err());
        assert!(run(1.0, 0.0, 0.5, 1.0).is_err());
        assert!(run(1.0, 0.1, -0.5, 1.0).is_err());
        assert!(run(1.0, 0.1, 0.5, -1.0).is_err());
    }

    #[test]
    fn the_volumes_are_the_same_at_1_2_and_8_threads() {
        // Every stop of the paper's network as a destination, twenty times over (80 pairs, and
        // with the line nodes as further destinations more than one block).
        let (graph, cost, frequency, wait) = paper();
        let origins: Vec<u32> = (0..140).map(|i| i % 14).collect();
        let destinations: Vec<u32> = (0..140).map(|i| (i * 5 + 3) % 14).collect();
        let flows: Vec<f64> = (0..140).map(|i| f64::from(i) / 7.0 + 0.3).collect();
        let run = |threads| {
            let (volume, expected) = strategies(
                &graph,
                &cost,
                &frequency,
                &wait,
                0.0,
                &origins,
                &destinations,
                &flows,
                threads,
            )
            .unwrap();
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
            (bits(&volume), bits(&expected))
        };
        let one = run(1);
        assert!(one.0.iter().any(|&bits| bits != 0));
        assert!(one == run(2) && one == run(8));
    }

    /// The expected riding minutes, minutes waited and boardings of the travellers from
    /// `origins` to `destinations` on the paper's network: three extras, the riding time on each
    /// riding arc, a waiting constant of 0.5 at each stop, and 1 on each boarding arc.
    fn papers_extras(origins: &[u32], destinations: &[u32], threads: usize) -> Vec<Vec<f64>> {
        let (graph, cost, frequency, wait) = paper();
        let riding: Vec<f64> =
            (0..18).map(|arc| if (6..12).contains(&arc) { cost[arc] } else { 0.0 }).collect();
        let boarding: Vec<f64> = (0..18).map(|arc| if arc < 6 { 1.0 } else { 0.0 }).collect();
        let (no_arc, no_node) = (vec![0.0; 18], vec![0.0; 14]);
        let flows = vec![1.0; origins.len()];
        let arcs: [&[f64]; 3] = [&riding, &no_arc, &boarding];
        let nodes: [&[f64]; 3] = [&no_node, &wait, &no_node];
        let found = strategies_with_extras(
            &graph,
            &cost,
            &frequency,
            &wait,
            0.0,
            origins,
            destinations,
            &flows,
            &arcs,
            &nodes,
            threads,
        );
        found.unwrap().2
    }

    #[test]
    fn the_papers_expected_minutes_riding_and_waiting_and_boardings_by_hand() {
        // From O: a wait for lines 1 and 2 of half their combined headway, 6 min: 3 min. Half
        // ride line 1, 25 min; half ride line 2 to Y, 7 + 6 min, and wait there for lines 3 and 4
        // (a combined frequency of 1 / 30 + 1 / 6 = 1 / 5 per min: 2.5 min), a sixth of them then
        // riding line 3 for 4 min and five sixths line 4 for 10 min: 9 min from Y. Riding:
        // 0.5 * 25 + 0.5 * (13 + 9) = 23.5; waiting: 3 + 0.5 * 2.5 = 4.25 (with the riding,
        // 27.75); boardings: 1 + 0.5. From Y: 9, 2.5, 1. On line 2 at X: 6 + 9 = 15, 2.5, 1.
        let extras = papers_extras(&[0, 2, 7], &[3, 3, 3], 1);
        let expected = [[23.5, 9.0, 15.0], [4.25, 2.5, 2.5], [1.5, 1.0, 1.0]];
        for (found, expected) in extras.iter().zip(expected) {
            for (found, expected) in found.iter().zip(expected) {
                assert!(near(*found, expected), "{extras:?}");
            }
        }
    }

    #[test]
    fn an_extra_is_not_a_number_without_a_way_and_zero_at_the_destination() {
        // From D back to O there is no line; from O to O there is nothing to do.
        let extras = papers_extras(&[3, 0], &[0, 0], 1);
        for extra in &extras {
            assert!(extra[0].is_nan() && extra[1] == 0.0, "{extras:?}");
        }
    }

    /// The two lines of `two_lines` with one extra, the riding minutes: the expected riding
    /// minutes of the travellers from stop 0 to stop 1.
    fn two_lines_riding(slow: f64) -> f64 {
        two_lines_riding_at(slow, 0.0)
    }

    /// `two_lines_riding` at a tolerance of the tie rule.
    fn two_lines_riding_at(slow: f64, tolerance: f64) -> f64 {
        let graph =
            Graph::new(6, vec![0, 0, 2, 4, 3, 5], vec![2, 4, 3, 5, 1, 1], vec![true; 6]).unwrap();
        let cost = [0.0, 0.0, 10.0, slow, 0.0, 0.0];
        let frequency = [1.0 / 20.0, 1.0 / 10.0, NONE, NONE, NONE, NONE];
        let wait = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (riding, no_node): ([f64; 6], [f64; 6]) = (cost, [0.0; 6]);
        let found = strategies_with_extras(
            &graph,
            &cost,
            &frequency,
            &wait,
            tolerance,
            &[0],
            &[1],
            &[60.0],
            &[&riding],
            &[&no_node],
            1,
        );
        found.unwrap().2[0][0]
    }

    #[test]
    fn an_extra_is_carried_over_the_attractive_lines_of_the_cost_and_no_others() {
        // A slow line of 16 min is attractive: (10 / 20 + 16 / 10) / (3 / 20) = 14 riding minutes.
        // One of 25 min is not, though its riding minutes would lower the extra: 10 min.
        assert!(near(two_lines_riding(16.0), 14.0), "{}", two_lines_riding(16.0));
        assert!(near(two_lines_riding(25.0), 10.0), "{}", two_lines_riding(25.0));
    }

    #[test]
    fn an_extra_is_carried_over_a_line_that_joined_within_the_tolerance() {
        // A slow line of 20.1 min joins at 1 %: (10 / 20 + 20.1 / 10) / (3 / 20) = 16.733 min.
        let riding = two_lines_riding_at(20.1, 0.01);
        assert!(near(riding, 50.2 / 3.0), "{riding}");
    }

    #[test]
    fn extras_change_neither_the_volumes_nor_the_costs() {
        let (graph, cost, frequency, wait) = paper();
        let (origins, destinations, flows) = ([0, 2, 7, 1], [3, 3, 3, 2], [1.0, 2.0, 3.0, 4.0]);
        let plain =
            strategies(&graph, &cost, &frequency, &wait, 0.0, &origins, &destinations, &flows, 1)
                .unwrap();
        let (no_arc, no_node) = (vec![1.0; 18], vec![1.0; 14]);
        let with = strategies_with_extras(
            &graph,
            &cost,
            &frequency,
            &wait,
            0.0,
            &origins,
            &destinations,
            &flows,
            &[&no_arc],
            &[&no_node],
            1,
        )
        .unwrap();
        assert!(plain.0 == with.0 && plain.1 == with.1);
    }

    #[test]
    fn extras_of_the_wrong_number_or_length_are_refused() {
        let (graph, cost, frequency, wait) = paper();
        let (arcs, nodes) = (vec![0.0; 18], vec![0.0; 14]);
        let run = |arc_extras: &[&[f64]], node_extras: &[&[f64]]| {
            strategies_with_extras(
                &graph,
                &cost,
                &frequency,
                &wait,
                0.0,
                &[0],
                &[3],
                &[1.0],
                arc_extras,
                node_extras,
                1,
            )
        };
        assert!(run(&[&arcs], &[&nodes]).is_ok());
        assert!(run(&[&arcs], &[]).is_err());
        assert!(run(&[&arcs[..17]], &[&nodes]).is_err());
        assert!(run(&[&arcs], &[&nodes[..13]]).is_err());
    }

    #[test]
    fn the_extras_are_the_same_at_1_2_and_8_threads() {
        // Every node of the paper's network to every node: 14 destinations, two blocks of 8.
        let origins: Vec<u32> = (0..196).map(|i| i % 14).collect();
        let destinations: Vec<u32> = (0..196).map(|i| i / 14).collect();
        let bits = |threads| {
            let extras = papers_extras(&origins, &destinations, threads);
            extras.iter().flatten().map(|v| v.to_bits()).collect::<Vec<u64>>()
        };
        let one = bits(1);
        assert!(one.iter().any(|&b| b != 0 && b != f64::NAN.to_bits()));
        assert!(one == bits(2) && one == bits(8));
    }
}
