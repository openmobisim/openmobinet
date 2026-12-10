//! The Python module `openmobinet._core`: the core's kernels behind Python names, nothing but
//! argument conversion.
//!
//! Arrays cross as bytes, little-endian: 32-bit unsigned integers for node and arc indices
//! (numpy's `"<u4"`), 64-bit floats for values (`"<f8"`), one byte per node for `through`. Every
//! length is checked on entry and a wrong input raises `ValueError`. A kernel runs without
//! holding Python's lock.

use std::sync::Arc;

use openmobinet_core::{distinct, graph, routes, strategies as transit, trees};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

/// The indices held in `bytes`, named `name` in the error raised when they are not whole.
fn indices(name: &str, bytes: &[u8]) -> PyResult<Vec<u32>> {
    if bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: {} bytes are not a whole number of 32-bit indices",
            bytes.len()
        )));
    }
    Ok(bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// The values held in `bytes`, named `name` in the error raised when they are not whole.
fn values(name: &str, bytes: &[u8]) -> PyResult<Vec<f64>> {
    if bytes.len() % 8 != 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: {} bytes are not a whole number of 64-bit values",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect())
}

/// Values as the bytes Python reads back with `numpy.frombuffer(..., "<f8")`.
fn value_bytes<'py>(py: Python<'py>, values: &[f64]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    PyBytes::new(py, &bytes)
}

/// Indices as the bytes Python reads back with `numpy.frombuffer(..., "<u4")`.
fn index_bytes<'py>(py: Python<'py>, indices: &[u32]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = indices.iter().flat_map(|index| index.to_le_bytes()).collect();
    PyBytes::new(py, &bytes)
}

/// A kernel's refusal as Python's `ValueError`.
fn refuse(error: &openmobinet_core::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A directed graph, built once and searched many times: `Graph(n_nodes, arc_from, arc_to,
/// through)`, the arcs' ends as indices and `through` as one byte per node (0: no route passes
/// through the node).
#[pyclass(frozen)]
struct Graph {
    inner: Arc<graph::Graph>,
}

#[pymethods]
impl Graph {
    #[new]
    fn new(n_nodes: usize, arc_from: &[u8], arc_to: &[u8], through: &[u8]) -> PyResult<Self> {
        let through = through.iter().map(|&mark| mark != 0).collect();
        let inner = graph::Graph::new(
            n_nodes,
            indices("arc_from", arc_from)?,
            indices("arc_to", arc_to)?,
            through,
        )
        .map_err(|error| refuse(&error))?;
        Ok(Self { inner: Arc::new(inner) })
    }

    /// The number of nodes.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }

    /// The number of arcs.
    #[getter]
    fn n_arcs(&self) -> usize {
        self.inner.n_arcs()
    }
}

/// The package's version as Python's packaging writes it (PEP 440), which is the version the
/// wheel carries: the workspace's version, a development release `X.Y.Z-dev` written
/// `X.Y.Z.dev0`.
#[pyfunction]
fn version() -> String {
    let cargo = openmobinet_core::version();
    match cargo.strip_suffix("-dev") {
        Some(release) => format!("{release}.dev0"),
        None => cargo.to_owned(),
    }
}

/// `load(graph, cost, od_origin, od_destination, od_flow, threads) -> (arc_flow, least_cost)`:
/// each pair's flow on its shortest route. A pair without a route has an infinite least cost
/// and loads nothing.
#[pyfunction]
fn load<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    od_origin: &[u8],
    od_destination: &[u8],
    od_flow: &[u8],
    threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let od_origin = indices("od_origin", od_origin)?;
    let od_destination = indices("od_destination", od_destination)?;
    let od_flow = values("od_flow", od_flow)?;
    let (arc_flow, least_cost) = py
        .detach(move || trees::load(&graph, &cost, &od_origin, &od_destination, &od_flow, threads))
        .map_err(|error| refuse(&error))?;
    Ok((value_bytes(py, &arc_flow), value_bytes(py, &least_cost)))
}

/// `costs(graph, cost, origins, destinations, extras, threads) -> (cost_matrix,
/// extra_matrices)`: the least cost from each origin to each destination, and for each array of
/// `extras` (a list of bytes, one value per arc) its sum along that route. Each matrix is origins
/// by destinations in row order.
#[pyfunction]
fn costs<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    origins: &[u8],
    destinations: &[u8],
    extras: Vec<Bound<'py, PyBytes>>,
    threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, Vec<Bound<'py, PyBytes>>)> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let origins = indices("origins", origins)?;
    let destinations = indices("destinations", destinations)?;
    let extras: Vec<Vec<f64>> = extras
        .into_iter()
        .map(|extra| values("extras", extra.as_bytes()))
        .collect::<PyResult<_>>()?;
    let (cost_matrix, extra_matrices) = py
        .detach(move || {
            let extras: Vec<&[f64]> = extras.iter().map(Vec::as_slice).collect();
            trees::costs(&graph, &cost, &origins, &destinations, &extras, threads)
        })
        .map_err(|error| refuse(&error))?;
    let extra_matrices = extra_matrices.iter().map(|matrix| value_bytes(py, matrix)).collect();
    Ok((value_bytes(py, &cost_matrix), extra_matrices))
}

/// `paths(graph, cost, od_origin, od_destination, threads) -> (lengths, arcs)`: each pair's
/// shortest route as its arcs from the origin to the destination; `lengths` the number of arcs
/// of each pair's route, `arcs` the routes one after the other.
#[pyfunction]
fn paths<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    od_origin: &[u8],
    od_destination: &[u8],
    threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let od_origin = indices("od_origin", od_origin)?;
    let od_destination = indices("od_destination", od_destination)?;
    let (lengths, arcs) = py
        .detach(move || trees::paths(&graph, &cost, &od_origin, &od_destination, threads))
        .map_err(|error| refuse(&error))?;
    Ok((index_bytes(py, &lengths), index_bytes(py, &arcs)))
}

/// `to_destination(graph, cost, destinations, threads) -> cost_matrix`: the least cost from every
/// node to each destination, destinations by nodes in row order.
#[pyfunction]
fn to_destination<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    destinations: &[u8],
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let destinations = indices("destinations", destinations)?;
    let matrix = py
        .detach(move || trees::to_destination(&graph, &cost, &destinations, threads))
        .map_err(|error| refuse(&error))?;
    Ok(value_bytes(py, &matrix))
}

/// What `shortest_routes` returns: the number of routes of each pair, each route's cost, each
/// route's number of arcs, and all routes' arcs one after the other.
type RouteBytes<'py> =
    (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>);

/// `shortest_routes(graph, cost, od_origin, od_destination, k, threads, link_penalty=0,
/// path_size_penalty=0, length=None) -> (routes_per_pair, route_cost, arcs_per_route, arcs)`: the
/// `k` cheapest loopless routes of each pair, cheapest first. A pair with fewer routes has those
/// it has. With a penalty the routes after the first differ: each is the cheapest at the costs the
/// routes found raise, by `link_penalty` times an arc's cost and by `path_size_penalty` times its
/// share of the first route's `length` (one value per arc), per route found that takes the arc.
#[pyfunction]
#[pyo3(signature = (graph, cost, od_origin, od_destination, k, threads, link_penalty=0.0, path_size_penalty=0.0, length=None))]
#[allow(clippy::too_many_arguments)]
fn shortest_routes<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    od_origin: &[u8],
    od_destination: &[u8],
    k: usize,
    threads: usize,
    link_penalty: f64,
    path_size_penalty: f64,
    length: Option<&[u8]>,
) -> PyResult<RouteBytes<'py>> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let od_origin = indices("od_origin", od_origin)?;
    let od_destination = indices("od_destination", od_destination)?;
    let length = length.map(|length| values("length", length)).transpose()?.unwrap_or_default();
    let found = py
        .detach(move || {
            let penalty = routes::Penalty {
                link: link_penalty,
                path_size: path_size_penalty,
                length: &length,
            };
            routes::differing_routes(
                &graph,
                &cost,
                &od_origin,
                &od_destination,
                k,
                &penalty,
                threads,
            )
        })
        .map_err(|error| refuse(&error))?;
    Ok((
        index_bytes(py, &found.routes_per_pair),
        value_bytes(py, &found.cost),
        index_bytes(py, &found.arcs_per_route),
        index_bytes(py, &found.arcs),
    ))
}

/// `distinct_routes(graph, cost, arc_group, od_origin, od_destination, k, threads)`: as
/// `shortest_routes`, but a route reaches no group twice; `arc_group` gives for each arc the group
/// it reaches, or 4 294 967 295 for none. For graphs in which the nodes a way has passed matter
/// only through the groups it has reached (a graph of stops); elsewhere a route can be missed.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn distinct_routes<'py>(
    py: Python<'py>,
    graph: &Graph,
    cost: &[u8],
    arc_group: &[u8],
    od_origin: &[u8],
    od_destination: &[u8],
    k: usize,
    threads: usize,
) -> PyResult<RouteBytes<'py>> {
    let graph = Arc::clone(&graph.inner);
    let cost = values("cost", cost)?;
    let arc_group = indices("arc_group", arc_group)?;
    let od_origin = indices("od_origin", od_origin)?;
    let od_destination = indices("od_destination", od_destination)?;
    let found = py
        .detach(move || {
            distinct::distinct_routes(
                &graph,
                &cost,
                &arc_group,
                &od_origin,
                &od_destination,
                k,
                threads,
            )
        })
        .map_err(|error| refuse(&error))?;
    Ok((
        index_bytes(py, &found.routes_per_pair),
        value_bytes(py, &found.cost),
        index_bytes(py, &found.arcs_per_route),
        index_bytes(py, &found.arcs),
    ))
}

/// `strategies(graph, arc_cost, arc_frequency, node_wait, od_origin, od_destination, od_flow,
/// threads, extras=None, extra_waits=None, tolerance=0.0) -> (arc_volume, expected_cost)`: the
/// optimal strategies of transit travellers (Spiess and Florian 1989). An arc's frequency is per
/// unit of time, infinite when nothing is waited for; `node_wait` is the waiting constant of each
/// node (one value per node). `tolerance` is the tie rule's: at a waiting node an arc less than
/// that share dearer than the node's least expected cost is attractive too (0: none is).
///
/// With `extras` (a list of bytes, one value per arc) and `extra_waits` (a list of as many, one
/// value per node, taken at a waiting node as its waiting constant is) it returns `(arc_volume,
/// expected_cost, expected_extras)`: each pair's expected value of each extra along its strategy,
/// one bytes per extra.
#[pyfunction]
#[pyo3(signature = (graph, arc_cost, arc_frequency, node_wait, od_origin, od_destination, od_flow, threads, extras=None, extra_waits=None, tolerance=0.0))]
#[allow(clippy::too_many_arguments)]
fn strategies<'py>(
    py: Python<'py>,
    graph: &Graph,
    arc_cost: &[u8],
    arc_frequency: &[u8],
    node_wait: &[u8],
    od_origin: &[u8],
    od_destination: &[u8],
    od_flow: &[u8],
    threads: usize,
    extras: Option<Vec<Bound<'py, PyBytes>>>,
    extra_waits: Option<Vec<Bound<'py, PyBytes>>>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let graph = Arc::clone(&graph.inner);
    let arc_cost = values("arc_cost", arc_cost)?;
    let arc_frequency = values("arc_frequency", arc_frequency)?;
    let node_wait = values("node_wait", node_wait)?;
    let od_origin = indices("od_origin", od_origin)?;
    let od_destination = indices("od_destination", od_destination)?;
    let od_flow = values("od_flow", od_flow)?;
    let with_extras = extras.is_some() || extra_waits.is_some();
    let read = |name: &str, arrays: Option<Vec<Bound<'py, PyBytes>>>| -> PyResult<Vec<Vec<f64>>> {
        arrays.unwrap_or_default().iter().map(|array| values(name, array.as_bytes())).collect()
    };
    let extras = read("extras", extras)?;
    let extra_waits = read("extra_waits", extra_waits)?;
    let (arc_volume, expected_cost, expected_extras) = py
        .detach(move || {
            let extras: Vec<&[f64]> = extras.iter().map(Vec::as_slice).collect();
            let extra_waits: Vec<&[f64]> = extra_waits.iter().map(Vec::as_slice).collect();
            transit::strategies_with_extras(
                &graph,
                &arc_cost,
                &arc_frequency,
                &node_wait,
                tolerance,
                &od_origin,
                &od_destination,
                &od_flow,
                &extras,
                &extra_waits,
                threads,
            )
        })
        .map_err(|error| refuse(&error))?;
    let mut out =
        vec![value_bytes(py, &arc_volume).into_any(), value_bytes(py, &expected_cost).into_any()];
    if with_extras {
        let expected: Vec<_> = expected_extras.iter().map(|extra| value_bytes(py, extra)).collect();
        out.push(PyList::new(py, expected)?.into_any());
    }
    PyTuple::new(py, out)
}

/// The compiled part of openmobinet.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Graph>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(costs, m)?)?;
    m.add_function(wrap_pyfunction!(paths, m)?)?;
    m.add_function(wrap_pyfunction!(to_destination, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_routes, m)?)?;
    m.add_function(wrap_pyfunction!(distinct_routes, m)?)?;
    m.add_function(wrap_pyfunction!(strategies, m)?)?;
    Ok(())
}
