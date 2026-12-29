# soc-Pokec Network Analysis: Testing Six Degrees of Separation

A reproducible, sampled test of the **six degrees of separation** theory
(small-world hypothesis) on the public soc-Pokec friendship network. The
project compares the full directed graph with its reciprocal (mutual)
friendship graph, measures sampled shortest-path lengths (degrees of separation)
alongside clustering and community structure, and includes a topology-based
link-prediction demo on a small visualization subgraph.

![Aggregate soc-Pokec graph counts, mutual-graph component coverage, and sampled network metrics. The figure contains no user or edge identifiers.](docs/images/pokec-mutual-summary.png)

## Testing six degrees of separation

The six degrees of separation hypothesis states that any two people in a large
social network are typically connected by a short chain of acquaintances (around
six hops or fewer). To test this on soc-Pokec, both
[`all_connections_analysis.ipynb`](all_connections_analysis.ipynb) (all
connections / undirected projection) and
[`mutual_friendships_analysis.ipynb`](mutual_friendships_analysis.ipynb)
(reciprocal friendships only) — as well as the Streamlit dashboard — sample
shortest-path lengths between random node pairs in the largest connected
component using Breadth-First Search (BFS).

In the curated mutual-graph snapshot (`seed = 42`, **10,000 sampled node
pairs** within the largest mutual component of 1,198,274 nodes), the average
shortest-path length is **5.67 hops**, supporting the six degrees of separation
hypothesis under mutual-friendship edges. Because shortest-path length is
estimated via sampling rather than all-pairs computation, this value is an
estimate rather than an exact graph statistic or diameter.

## Results snapshot

The curated snapshot uses the **mutual** graph mode and random seed 42. Its
aggregated metrics are in [`network_summary_mutual.csv`](docs/results/network_summary_mutual.csv);
the run settings are in [`analysis_settings_mutual.json`](docs/results/analysis_settings_mutual.json).

| Measure | Result | Scope |
| --- | ---: | --- |
| Directed input | 1,632,803 nodes; 30,622,564 directed edges | SNAP relationship list |
| Undirected projection | 22,301,964 edges | Every directed relation treated as undirected |
| Reciprocal ties | 8,320,600 edges | Mutual graph |
| Largest mutual component | 1,198,274 nodes; 8,312,834 edges | 73.4% of loaded nodes |
| Average degree | 13.87 | Largest mutual component |
| Mean shortest-path length (avg. degrees of separation) | 5.67 | 10,000 sampled node pairs |
| Average clustering coefficient | 0.1050 | 10,000 sampled nodes |
| Louvain modularity | 0.7855 across 37 communities | BFS sample of 50,000 nodes |

The dashboard also includes a link-prediction demo. It holds out observed
links from the graph used to compute features, pairs them with unique sampled
non-links, and trains logistic regression on a stratified split. Features
include common neighbors, Jaccard similarity, Adamic–Adar, and node degrees.
The corrected evaluation has no recorded performance score in this release.

These values describe one saved configuration. Path length, clustering,
community detection, centrality, and link prediction are sampled; they are not
exact statistics for every node or every possible link. The results do not
support conclusions about individual users.

## Reproduce

Use Python 3.10 or newer. The full graph can require substantial memory; the
original project recommends at least 16 GB RAM and 32 GB for more headroom.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python setup_data.py
streamlit run app.py
```

`setup_data.py` downloads the SNAP relationship list and its accompanying
dataset notes. In the dashboard, choose a graph mode and keep the seed and
sampling settings shown in [`analysis_settings_mutual.json`](docs/results/analysis_settings_mutual.json)
to reproduce the saved mutual-graph snapshot. The dashboard does not use the
profile file.

Rebuild the aggregate figure from the curated summary files with:

```bash
python scripts/build_summary_figure.py
```

The dashboard saves aggregate metrics and summary tables under `outputs/`.
Downloaded data and generated outputs are ignored. The interactive network
explorer operates on source node IDs locally; do not publish profile data or
node- and edge-level exports.

## Dataset and attribution

The relationship list is distributed by [Stanford SNAP](https://snap.stanford.edu/data/soc-Pokec.html).
The original dataset notes, including creator attribution and data description,
are preserved in [`soc-pokec-readme.txt`](soc-pokec-readme.txt). This repository
downloads the relationship list only and does not redistribute the dataset.

The analysis uses NetworkX for graph metrics and community detection,
scikit-learn for the link-prediction baseline, and Streamlit for the dashboard.
