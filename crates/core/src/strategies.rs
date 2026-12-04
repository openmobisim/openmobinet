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
    order: Vec<u32>,
    volume: Vec<f64>,
    heap: BinaryHeap<Event>,
}

impl Strategy {
    fn new(n_nodes: usize, n_arcs: usize) -> Self {
        Self {
            cost: vec![f64::INFINITY; n_nodes],
            weighted: vec![0.0; n_nodes],
            frequency: vec![0.0; n_nodes],
            best: vec![NO_ARC; n_nodes],
            is_final: vec![false; n_nodes],
            attractive: vec![false; n_arcs],
            attractive_arcs: Vec::new(),
            order: Vec::with_capacity(n_nodes),
            volume: vec![0.0; n_nodes],
            heap: BinaryHeap::new(),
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

    /// The forward pass: the flows of `rows` (origin, flow) sent down the strategy, added to
    /// `arc_volume`. Nodes are taken in falling cost, so a node has all its flow when its turn
    /// comes.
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
/// waiting node. A pair without a way has an infinite expected cost and sends nothing; a pair
/// from a node to itself costs zero.
///
/// # Errors
/// When an array has the wrong length, a node does not exist, a cost, frequency, wait or flow is
/// out of its range, a node mixes arcs with and without a frequency, or the threads cannot be
/// started.
#[allow(clippy::too_many_arguments)]
pub fn strategies(
    graph: &Graph,
    arc_cost: &[f64],
    arc_frequency: &[f64],
    node_wait: &[f64],
    od_origin: &[u32],
    od_destination: &[u32],
    od_flow: &[f64],
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let waiting = check(graph, arc_cost, arc_frequency, node_wait)?;
    if od_origin.len() != od_destination.len() || od_origin.len() != od_flow.len() {
        return Err(Error::new(format!(
            "od_origin, od_destination and od_flow have {}, {} and {} rows",
            od_origin.len(),
            od_destination.len(),
            od_flow.len()
        )));
    }
    for (name, nodes) in [("od_origin", od_origin), ("od_destination", od_destination)] {
        if let Some(row) = nodes.iter().position(|&node| node as usize >= graph.n_nodes()) {
            return Err(Error::new(format!(
                "{name}[{row}] is node {}, and there are {} nodes",
                nodes[row],
                graph.n_nodes()
            )));
        }
    }
    if let Some(row) = od_flow.iter().position(|flow| !flow.is_finite() || *flow < 0.0) {
        return Err(Error::new(format!(
            "od_flow[{row}] is {}: a flow is zero or more",
            od_flow[row]
        )));
    }
    let net = Network { graph, cost: arc_cost, frequency: arc_frequency, wait: node_wait, waiting };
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
        let mut strategy = Strategy::new(graph.n_nodes(), graph.n_arcs());
        let mut block_volume = vec![0.0; graph.n_arcs()];
        let mut block_cost = Vec::new();
        for (destination, rows) in block {
            strategy.find(&net, *destination);
            let flows: Vec<(u32, f64)> =
                rows.iter().map(|&row| (od_origin[row], od_flow[row])).collect();
            strategy.send(&net, &flows, &mut block_volume);
            block_cost
                .extend(rows.iter().map(|&row| (row, strategy.cost[od_origin[row] as usize])));
        }
        (block_volume, block_cost)
    })?;
    let mut arc_volume = vec![0.0; graph.n_arcs()];
    let mut expected_cost = vec![f64::INFINITY; od_origin.len()];
    for (block_volume, block_cost) in blocks {
        for (total, volume) in arc_volume.iter_mut().zip(&block_volume) {
            *total += volume;
        }
        for (row, cost) in block_cost {
            expected_cost[row] = cost;
        }
    }
    Ok((arc_volume, expected_cost))
}

#[cfg(test)]
mod tests {
    use super::strategies;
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
            strategies(&graph, &cost, &frequency, &wait, &[0, 2, 7], &[3, 3, 3], &[1.0; 3], 1)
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
            strategies(&graph, &cost, &frequency, &wait, &[0], &[3], &[1.0], 1).unwrap();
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
        // Nodes: 0 and 1 the stops, 2 and 3 the fast line, 4 and 5 the slow line.
        let graph =
            Graph::new(6, vec![0, 0, 2, 4, 3, 5], vec![2, 4, 3, 5, 1, 1], vec![true; 6]).unwrap();
        let cost = [0.0, 0.0, 10.0, slow, 0.0, 0.0];
        let frequency = [1.0 / 20.0, 1.0 / 10.0, NONE, NONE, NONE, NONE];
        let wait = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        strategies(&graph, &cost, &frequency, &wait, &[0], &[1], &[60.0], 1).unwrap()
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
    fn a_pair_without_a_way_costs_infinity_and_sends_nothing() {
        let (graph, cost, frequency, wait) = paper();
        // From D back to O there is no line.
        let (volume, expected) =
            strategies(&graph, &cost, &frequency, &wait, &[3], &[0], &[5.0], 1).unwrap();
        assert!(expected[0].is_infinite());
        assert!(volume.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_node_with_arcs_with_and_without_a_frequency_is_refused() {
        let graph = Graph::new(2, vec![0, 0], vec![1, 1], vec![true; 2]).unwrap();
        let mixed =
            strategies(&graph, &[1.0, 1.0], &[0.1, NONE], &[0.5, 0.0], &[0], &[1], &[1.0], 1);
        assert!(mixed.is_err());
    }

    #[test]
    fn values_out_of_their_range_are_refused() {
        let graph = Graph::new(2, vec![0], vec![1], vec![true; 2]).unwrap();
        let run = |cost: f64, frequency: f64, wait: f64, flow: f64| {
            strategies(&graph, &[cost], &[frequency], &[wait, 0.0], &[0], &[1], &[flow], 1)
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
}
