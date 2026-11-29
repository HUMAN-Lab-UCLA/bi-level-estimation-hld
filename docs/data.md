# Data

The code reads three kinds of input:

1. **Public data** (LEHD LODES, Census Gazetteer, ACS, TIGER). `hldcal fetch` downloads it and
   `hldcal prepare` converts it.
2. **A road network** in the open two-table format below. The paper's network was built from OpenStreetMap roads
   and GTFS transit. It is not distributed with the repository and is available from the authors on request.
3. **Traffic counts** with a detector-to-link map, used by the flow loss `L_f`. PeMS is public; the paper's
   detector-to-link map is available from the authors on request.

All inputs live under one data directory: `data/` in the repository, or the directory named by the
`HLDCAL_DATA` environment variable (a relative value is taken from the working directory). The data directory is
git-ignored. Every command that builds instances first checks its inputs and stops, before any work, with a list of
the missing files and a pointer to this page.

```
data/
  raw/lodes/        ca_od_main_JT00_2019.csv.gz  ca_xwalk.csv.gz  ca_wac_S000_JT00_2019.csv.gz  ca_rac_S000_JT00_2019.csv.gz
  raw/gazetteer/    2020_Gaz_tracts_national.txt
  raw/acs/          seq0022/e20195ca0022000.txt  seq0027/e20195ca0027000.txt  geography.xlsx
  raw/tiger/        tl_2020_06_tract.zip
  raw/network/      a MATSim network to convert, if you have one (input of hldcal prepare network)
  raw/pems/         your station-hour counts and detector-to-link map (input of hldcal prepare counts)
  processed/        la_tract_od_2019.parquet  la_tract_sectors_2019.parquet  la_tracts_2020.gpkg
  network/          links.parquet  nodes.parquet  [network.json]
  counts/           detector_counts.parquet  detector_links.parquet
  cache/pools/      route pools (written by hldcal build)
```

You can move any entry with a `[paths]` section in a config file, for example `network = "/elsewhere/net"`, or
with `--set paths.network=...` on the command line. In a config file, a relative `data_root` is taken from the
file's root and the other relative entries from the data root; relative `--set` values are taken from the working
directory. An unknown key is an error that lists the valid ones.

| Key | Default | Content |
|---|---|---|
| `data_root` | `data/` under the base config's root | the data directory; `$HLDCAL_DATA` overrides the config, `--set` overrides both |
| `od` | `processed/la_tract_od_2019.parquet` | LODES OD table (`hldcal prepare lodes`) |
| `sectors` | `processed/la_tract_sectors_2019.parquet` | LODES sector table (`hldcal prepare lodes`), for `match20` |
| `gazetteer` | `raw/gazetteer/2020_Gaz_tracts_national.txt` | tract centroids |
| `acs_seq27`, `acs_seq22` | `raw/acs/seq0027`, `raw/acs/seq0022` | ACS summary file sequences (`e*.txt`) |
| `acs_geography` | `raw/acs/geography.xlsx` | ACS geography file |
| `network` | `network` | `links.parquet`, `nodes.parquet`, optional `network.json` |
| `counts` | `counts` | `detector_counts.parquet`, `detector_links.parquet` |
| `cache` | `cache` | route pools (`cache/pools`) |
| `tracts` | `processed/la_tracts_2020.gpkg` | tract polygons for the maps figure; `make_figures.py` reads this default (under `$HLDCAL_DATA` or `data/`) unless given `--tracts` |

A config file's root is the parent of `configs/` for a file in `configs/`, else the file's directory; the base
config is the one that inherits nothing. [method.md](method.md#configuration) gives the full rules.

## Public data

| Dataset | Files | Source | Used for |
|---|---|---|---|
| LEHD LODES 8, California, 2019 | `ca_od_main_JT00_2019.csv.gz`, `ca_xwalk.csv.gz`, `ca_wac_S000_JT00_2019.csv.gz`, `ca_rac_S000_JT00_2019.csv.gz` | <https://lehd.ces.census.gov/data/lodes/LODES8/ca/> | Commute flows between tracts (OD); log jobs `ln A_j`, with `A_j` the number of commuters arriving at workplace tract `j` in the OD table (county residents, from other tracts), computed as `ln max(A_j, 1)`; jobs (WAC) and resident workers (RAC) by sector for the sector match |
| 2020 Census Gazetteer, tracts | `2020_Gaz_tracts_national.txt` | <https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/> | Tract internal points (centroids) |
| ACS 2015-2019 5-year summary file, California, sequences 0022 and 0027 | `e20195ca0022000.txt`, `e20195ca0027000.txt`, geography file `ca.xlsx` (saved as `geography.xlsx`) | <https://www2.census.gov/programs-surveys/acs/summary_file/2019/> | Tract commute mode shares (B08301), with B08303 and B08013 to screen tracts |
| TIGER/Line 2020 tracts, California | `tl_2020_06_tract.zip` | <https://www2.census.gov/geo/tiger/TIGER2020/TRACT/> | Tract polygons, used only by the maps figure |

```bash
hldcal fetch                                           # about 170 MB into data/raw
hldcal prepare lodes  --raw data/raw/lodes --out data/processed
hldcal prepare tracts --tiger data/raw/tiger/tl_2020_06_tract.zip --out data/processed/la_tracts_2020.gpkg
```

`prepare lodes` writes the LA County tract-to-tract table: 1,245,787 tract pairs and 3,693,613 jobs. It also writes
the sector table of 2,495 tracts (every county tract with LODES jobs or resident workers). The row order of the OD
table matters, because ties in the destination ranking follow it. The command reproduces the order of the table
behind the paper's runs. The ACS files need no preparation and no API key.

The Census Bureau has since revised the LODES block-to-tract crosswalk (`ca_xwalk.csv.gz`), so a fresh download
gives 1,245,839 tract pairs, about 370 of which differ from the paper's table. For the paper's exact inputs, run
`prepare lodes` and then replace `data/processed/la_tract_od_2019.parquet` with the copy attached to the
[`preprint-v1` release](https://github.com/HUMAN-Lab-UCLA/bi-level-estimation-hld/releases/tag/preprint-v1).

**Origin order.** `configs/origin_order_la2019.txt` lists the 2,494 home tracts of the OD table (LA County tract GEOIDs,
public identifiers) in the order of the paper's runs, by LODES commuters. The estimation and validation origins are
drawn from this order (`split_seed = 21`); [reproduction.md](reproduction.md#tracts-and-origins) relates these counts to
the paper's. The file is needed to reproduce the paper's split exactly. Ties in the ranking were broken in an order that
no simple rule reproduces. If the file is missing, or if its tracts are not exactly the home tracts connected to your
network, origins are ranked by jobs (descending) and then GEOID, and a warning says that the split differs from the
paper's. `run.json`, `post.json` and the `hldcal build` output record `origin_order_pinned` (true or false);
`instance.origin_order = "none"` turns the file off without a warning.

## Road network

The paper's network was built from OpenStreetMap roads (length, free-flow speed, capacity) and GTFS transit. It is
not part of the repository and is available from the authors on request. The code reads two tables:

`links.parquet`, one row per directed link:

| column | type | meaning |
|---|---|---|
| `link_id` | str | unique link id (the detector map refers to it) |
| `from_node`, `to_node` | str | node ids (no self-loops) |
| `length_m` | float | length in meters, > 0 |
| `free_speed_mps` | float | free-flow speed in m/s, > 0 |
| `capacity_vph` | float | capacity in vehicles per hour, > 0 |
| `modes` | str | comma-separated modes, e.g. `car,bus` |

`nodes.parquet`: `node_id` (str), `x`, `y` (float, meters in a projected CRS).

The optional `network.json` holds `{"crs": "EPSG:...."}`.

- **Car links.** Only links whose `modes` include `car` are routed. Car and carpool share these routes. Walk,
  bicycle and transit have no network routes: each of their choices loads a single connector link that the
  instance builder creates. Their travel times come from straight-line distances between tract centroids at 4.8,
  15 and 22 km/h. Walking is available up to 5 km and cycling up to 15 km.
- **Congestion.** Links are congestible under a BPR function `t0 (1 + 0.15 (f/c)^4)`, where `c` is the hourly
  capacity times 4 (the 6-10 am window). The BPR parameters are an assumption of the model, not per-link data.
- **Coordinates.** Tract centroids are projected to `instance.crs` (default EPSG:26945, California zone V,
  meters), the CRS of the paper's network. Each centroid snaps to the nearest car node, whose coordinates are used
  as stored, so give node coordinates in the same metric CRS. If `network.json` gives another `crs`, building
  stops with an error: set `instance.crs` to the network's CRS (in the config or with
  `--set instance.crs=EPSG:...`). A median centroid-to-node distance above 5 km gives a warning.

**Building a network from OpenStreetMap and GTFS.** One route is
[pt2matsim](https://github.com/matsim-org/pt2matsim): build a MATSim multimodal network from an OSM extract (and
map GTFS schedules onto it), then convert it:

```bash
hldcal prepare network --matsim data/raw/network/network.xml.gz --out data/network
```

Any other tool works if it writes the two tables, for example [osmnx](https://github.com/gboeing/osmnx)
(`graph_from_place`, then export the edges with length, speed and an assumed capacity per road class). Results
depend on the network, so expect numbers close to the paper's but not identical.

## Traffic counts

`L_f` compares modeled link flows with detector counts. It needs two tables in `data/counts/`:

| file | columns |
|---|---|
| `detector_counts.parquet` | `detector_id` (int), `count` (float: vehicles over 6-10 am) |
| `detector_links.parquet` | `link_id` (str), `detector_id` (int); one detector per link |

A detector's modeled flow is the mean over its links. The loss is the root-mean-square error of log flows with
a free intercept. `hldcal post` records in post.json the detectors matched to links of the estimation instance
(`detectors_matched`) and the mean number of links per detector (`links_per_detector`). The paper's detector map
holds 1,593 detectors on 5,511 links; at county scale, 1,567 of them have links in the estimation instance (3.4
links each) and enter `L_f`.

The paper used Caltrans PeMS mainline detectors (vehicle detector stations) on the freeways of LA County. Their
flows were averaged by hour of day over weekdays and matched to network links. The paper's count tables are not
distributed with the repository; PeMS is public, and the paper's detector-to-link map is available from the
authors on request. To build your own:

1. Register (free) at <https://pems.dot.ca.gov> and download the District 7 *Station Hour* files and station
   metadata for the period you want.
2. Make one CSV with the columns `Station`, `Hour` (0-23), `Total Flow` (mean vehicles in that hour) and
   `Lane Type` (`ML` for mainline).
3. Match stations to network links, for example by snapping each station's coordinates to the nearest link of
   the same freeway and direction, and spreading it over the contiguous links it represents. Write a CSV with
   the columns `link` and `vds`.
4. Convert:

```bash
hldcal prepare counts --pems data/raw/pems/station_hour.csv --link-map data/raw/pems/link_to_vds.csv \
  --out data/counts
```

The default window is hours 6 to 9, which covers 6:00 to 10:00. `hldcal calibrate` and `hldcal mesh` need the
counts and stop before building anything when they are missing. Without them, `hldcal post` warns and writes
post.json without losses.

## Terms of use

LODES, the ACS, the Gazetteer and TIGER/Line are public-domain products of the U.S. Census Bureau. OpenStreetMap
data is licensed under the [ODbL](https://opendatacommons.org/licenses/odbl/). PeMS data is subject to the
Caltrans terms of use. Route-pool caches and solver iterates derived from a network carry its link ids and
prices, so share them only if the network's terms allow it.
