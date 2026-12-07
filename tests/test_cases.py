"""`write_case` then `read_case`: the same tables, classes, parameters and settings come back."""

import tomllib
import warnings
from pathlib import Path

import pandas as pd
import pytest

import openmobinet as omn

pytestmark = pytest.mark.filterwarnings("ignore::openmobinet.TableWarning")  # tested in test_warnings.py

TNTP = Path(__file__).parent / "fixtures" / "sioux_falls" / "SiouxFalls_"


def sioux_falls():
    files = {name: f"{TNTP}{name}.tntp" for name in ("net", "trips", "node", "flow")}
    return omn.convert.from_tntp(files["net"], files["trips"], node=files["node"], flow=files["flow"])


def connected_case():
    """A hand-made case in metres whose zone Z gets a centroid and connectors, two classes, its own settings."""
    nodes = pd.DataFrame({"node_id": ["a", "b"], "x_m": [0.0, 200.0], "y_m": [0.0, 0.0]})
    links = pd.DataFrame(
        {
            "link_id": ["ab", "ba"],
            "upstream": ["a", "b"],
            "downstream": ["b", "a"],
            "modes": ["car;bike;walk"] * 2,
            "car_speed_km_h": [50.0, 50.0],
            "no_trucks": [True, False],
        }
    )
    zones = pd.DataFrame({"zone_id": ["Z", "B"], "node_id": [None, "b"], "x_m": [10.0, 200.0], "y_m": [20.0, 0.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        network = omn.Network.from_tables(nodes, links, zones, bike_speed=12.0).connect()
    demand = omn.Demand.from_table(
        pd.DataFrame(
            {
                "origin": ["Z", "B"],
                "destination": ["B", "Z"],
                "class_id": ["car user", "truck"],
                "modes": ["car;bike", "car"],
                "trips_per_h": [10.0, 2.5],
            }
        ),
        network,
    )
    classes = omn.Classes(
        {
            "car user": {"coefficients": {"car_drive_min": 1.0, "bike.stress_m": 0.25}},
            "truck": {"car_equivalent": 2.5, "barred": "no_trucks"},
        }
    )
    settings = {"method": "msa", "gap": 1e-5, "max_iterations": 200, "congestion": True}
    return omn.Case("hand made", network, demand, classes, None, settings, {"links": 'Typed by hand, "two" links'})


@pytest.mark.parametrize("make", [sioux_falls, connected_case], ids=["sioux_falls", "connected"])
def test_the_tables_come_back_equal(tmp_path, make):
    case = make()
    omn.write_case(case, tmp_path / "case")
    back = omn.read_case(tmp_path / "case")
    pd.testing.assert_frame_equal(back.network.nodes, case.network.nodes)
    pd.testing.assert_frame_equal(back.network.links, case.network.links)
    pd.testing.assert_frame_equal(back.network.zones, case.network.zones)
    pd.testing.assert_frame_equal(back.demand.table, case.demand.table)


def test_the_classes_parameters_settings_and_source_come_back(tmp_path):
    case = connected_case()
    omn.write_case(case, tmp_path / "case")
    back = omn.read_case(tmp_path / "case")
    assert back.name == "hand made"
    assert back.network.parameters == {"bike_speed": 12.0, "walk_speed": 4.8}
    assert back.settings == case.settings
    assert back.classes.to_dict() == case.classes.to_dict()
    assert back.source == case.source


def test_case_toml_has_the_documented_layout(tmp_path):
    omn.write_case(connected_case(), tmp_path / "case")
    with open(tmp_path / "case" / "case.toml", "rb") as file:
        document = tomllib.load(file)
    assert document["format"] == 1 and document["name"] == "hand made"
    assert document["parameters"]["bike_speed"] == 12.0 and document["parameters"]["method"] == "msa"
    assert document["classes"]["truck"]["barred"] == "no_trucks"
    assert document["classes"]["car user"]["coefficients"]["bike.stress_m"] == 0.25
    assert document["source"]["links"] == 'Typed by hand, "two" links'


# A case written into a folder that holds another case: DOTNET has transit lines and zone points, the hand-made
# case neither.
def written_over(folder, first, then):
    omn.write_case(first, folder)
    omn.write_case(then, folder)
    return omn.read_case(folder)


@pytest.mark.parametrize("part", ["transit", "zone_points"])
def test_a_case_without_a_part_written_over_one_with_it_reads_back_without_it(tmp_path, part):
    assert getattr(written_over(tmp_path / "case", omn.case("dotnet"), connected_case()), part) is None


@pytest.mark.parametrize("part", ["transit", "zone_points"])
def test_a_case_with_a_part_written_over_one_without_it_reads_back_with_it(tmp_path, part):
    assert getattr(written_over(tmp_path / "case", connected_case(), omn.case("dotnet")), part) is not None


def test_a_case_written_into_a_folder_leaves_the_folders_other_files(tmp_path):
    (tmp_path / "case").mkdir()
    (tmp_path / "case" / "LICENCE.md").write_text("my licence", encoding="utf-8")
    omn.write_case(omn.case("dotnet"), tmp_path / "case")
    omn.write_case(connected_case(), tmp_path / "case")
    assert (tmp_path / "case" / "LICENCE.md").read_text(encoding="utf-8") == "my licence"


def test_the_credit_comes_back(tmp_path):
    case = connected_case()
    case.network = case.network.replace()
    case.network.credit = "© the makers"
    omn.write_case(case, tmp_path / "case")
    assert omn.read_case(tmp_path / "case").network.credit == "© the makers"
