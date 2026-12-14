# The published trips of the two built-in cases

Source: "openmobisim example cases", version 2 (Zenodo, doi:10.5281/zenodo.24585967), the cases `dotnet` and
`delft`: each case's `trips.parquet`, copied unchanged. Licence: Creative Commons Attribution 4.0 (CC BY 4.0).
Delft's trips were made for that record from the Global Human Settlement Layer (European Commission's Joint
Research Centre; CC BY 4.0, © European Union, 1995–2026) and Rijkswaterstaat's motorway counts (INWEVA 2025; CC0
1.0); DOTNET's are synthetic.

| File | What it holds |
|---|---|
| `dotnet_trips.parquet` | the 39 919 trips of DOTNET, a synthetic city, one row per traveller |
| `delft_trips.parquet` | the 37 649 trips of Delft, one row per traveller |

Each row: `trip_id`, the origin's and destination's longitude and latitude (`origin_lon_deg`, `origin_lat_deg`,
`destination_lon_deg`, `destination_lat_deg`, degrees), `departure_s` (seconds after midnight), `class_id` and
`modes` (the modes the traveller may use, separated by `;`). The tests recount the built-in cases' demand from them.
`class_id` holds the record's class names; the built-in cases name each class by its modes instead (the map
`CLASS_NAMES` of `cases/make/from_openmobisim.py`, `CLASS_OF_PUBLISHED` in the tests).

# The published timetables of the two built-in cases

Source: the same record, each case's `gtfs.zip`, copied unchanged: `dotnet_gtfs.zip` (synthetic, made for that
record; CC BY 4.0) and `delft_gtfs.zip` (the Dutch national GTFS feed, published by OVapi from the NDOV data of the
Dutch transit agencies, which do not endorse this use; CC0 1.0), each for one service day. The tests recount the
built-in cases' lines from them: the departures of each route and sequence of stops between 07:30 and 09:30.
