"""
Generates the complete, self-contained Jupyter Notebook: Network_Resilience_Analysis.ipynb
Aligned strictly with the Social Network Analysis (SNA) undergraduate syllabus.
"""

import nbformat as nbf
import json
import os

nb = nbf.v4.new_notebook()

cells = []

# Title & Metadata
cells.append(nbf.v4.new_markdown_cell("""# How Fragile Is a Social Network?
## A Study of Network Structure, Growth, Anomalies, and Resilience
**Undergraduate Social Network Analysis (SNA) Mini-Project**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com)

---

### Project Team & Work Distribution
- **Member 1 (Roll No: [PLACEHOLDER_1])**: Dataset curation, baseline network statistics, and structural visualizations (Module 1).
- **Member 2 (Roll No: [PLACEHOLDER_2])**: Network growth model generation (Erdős–Rényi, Barabási–Albert) and comparative topology analysis (Module 2).
- **Member 3 (Roll No: [PLACEHOLDER_3])**: Structural anomaly detection and network resilience/failure experiments (Modules 3 & 4).
- **Member 4 (Roll No: [PLACEHOLDER_4])**: Independent Cascade information diffusion simulations, cross-module integration, and report compilation (Module 5).

---

### Executive Overview & Objectives
Social networks form the operational backbone of modern communication, collaboration, and information dissemination. However, their structural topology also governs their vulnerability to targeted node loss and their capacity to transmit information. This mini-project conducts a comprehensive empirical study of the **Stanford SNAP Facebook Combined Ego Networks** dataset ($N = 4,039$, $E = 88,234$) through five interconnected syllabus-aligned modules:
1. **Network Analysis & Visualization**: Computing fundamental topological metrics (degree, density, clustering, transitivity, components) and visualizing network structural layout and local clustering distributions.
2. **Growth Model Comparison**: Evaluating how the real Facebook graph compares against Erdős–Rényi (random) and Barabási–Albert (preferential attachment) generative models.
3. **Structural Anomaly Detection**: Identifying topological outliers using multidimensional feature extraction (degree, clustering, betweenness centrality) with an unsupervised Isolation Forest implementation.
4. **Network Resilience Analysis**: Stress-testing network connectivity under random node removal, targeted hub removal (degree-based), and targeted bridge removal (betweenness-based).
5. **Information Diffusion Simulation**: Simulating cascade behavior across different seed-selection strategies using the Independent Cascade (IC) model across intact and degraded network states.
"""))

# Cell 1: Environment Setup & Imports
cells.append(nbf.v4.new_markdown_cell("""## 0. Environment Setup & Dependency Loading
First, we verify and import our analytical stack (`networkx`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `scipy`). We also ensure that output directories are created automatically and the dataset is retrieved directly from the Stanford SNAP repository.
"""))

cells.append(nbf.v4.new_code_cell("""import os
import sys
import gzip
import time
import random
import urllib.request
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# Ensure stdout handles UTF-8 cleanly
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Configure clean aesthetic matplotlib styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#eeeeee'
plt.rcParams['grid.linestyle'] = '--'

# Create output directories
DATA_DIR = "data"
RESULTS_DIR = "results"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Dataset URL from Stanford SNAP
DATA_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
DATA_FILE = os.path.join(DATA_DIR, "facebook_combined.txt.gz")

if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATA_URL}...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    print("Download complete.")
else:
    print(f"Dataset already exists at: {DATA_FILE}")

# Load undirected network into NetworkX
with gzip.open(DATA_FILE, 'rt') as f:
    G = nx.read_edgelist(f, nodetype=int)

print(f"Network successfully loaded!")
print(f"Nodes: {G.number_of_nodes():,} | Edges: {G.number_of_edges():,}")
"""))

# Module 1: Network Analysis
cells.append(nbf.v4.new_markdown_cell("""---
## Module 1: Network Analysis and Visualization

### 1.1 Mathematical Formulation
To quantify the macroscopic structure of the social network $G = (V, E)$, we compute the following core metrics:

1. **Average Degree ($\langle k \rangle$)**:
   $$\\langle k \\rangle = \\frac{1}{N} \\sum_{i \\in V} k_i = \\frac{2E}{N}$$
2. **Network Density ($D$)**: The ratio of actual edges to the maximum possible edges in an undirected graph:
   $$D = \\frac{2E}{N(N - 1)}$$
3. **Local Clustering Coefficient ($C_i$)**: The fraction of pairs of neighbors of node $i$ that are directly connected (triadic closure):
   $$C_i = \\frac{2 e_i}{k_i(k_i - 1)}$$
   where $e_i$ is the number of triangles connected to node $i$. The **Average Clustering Coefficient** is $C = \\frac{1}{N} \\sum_{i \\in V} C_i$.
4. **Global Transitivity ($T$)**: The ratio of three times the number of triangles to the number of connected triplets:
   $$T = \\frac{3 \\times \\text{Number of Triangles}}{\\text{Number of Connected Triplets of Vertices}}$$
"""))

cells.append(nbf.v4.new_code_cell("""# Compute fundamental network metrics
n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
degrees = [d for _, d in G.degree()]
avg_degree = np.mean(degrees)
median_degree = np.median(degrees)
max_degree = np.max(degrees)
min_degree = np.min(degrees)
density = nx.density(G)
avg_clustering = nx.average_clustering(G)
transitivity = nx.transitivity(G)
n_components = nx.number_connected_components(G)
largest_cc = max(nx.connected_components(G), key=len)
lcc_size = len(largest_cc)

m1_summary = pd.DataFrame({
    "Metric": [
        "Total Nodes (N)",
        "Total Edges (E)",
        "Average Degree (<k>)",
        "Median Degree",
        "Min Degree",
        "Max Degree (Top Hub)",
        "Network Density (D)",
        "Average Clustering Coefficient (C)",
        "Global Transitivity (T)",
        "Number of Connected Components",
        "Largest Connected Component Size",
        "Fraction in Largest Component"
    ],
    "Value": [
        f"{n_nodes:,}",
        f"{n_edges:,}",
        f"{avg_degree:.4f}",
        f"{median_degree:.1f}",
        f"{min_degree}",
        f"{max_degree}",
        f"{density:.6f}",
        f"{avg_clustering:.4f}",
        f"{transitivity:.4f}",
        f"{n_components}",
        f"{lcc_size:,}",
        f"{lcc_size / n_nodes:.4%}"
    ]
})

m1_summary.to_csv(os.path.join(RESULTS_DIR, "table1_network_summary.csv"), index=False)
m1_summary
"""))

cells.append(nbf.v4.new_markdown_cell("""### 1.2 Degree Distribution Visualizations
We plot the empirical degree distribution in both linear scale (histogram with density estimation) and log-log scale. In social networks, degree distributions typically exhibit a heavy tail indicating the presence of rare but highly connected hubs.
"""))

cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Subplot A: Linear Histogram
counts, bins, _ = ax1.hist(degrees, bins=50, color='#1f77b4', edgecolor='#0d47a1', alpha=0.8, density=True)
ax1.axvline(avg_degree, color='#d62728', linestyle='--', linewidth=2, label=f'Mean Degree ({avg_degree:.1f})')
ax1.axvline(median_degree, color='#2ca02c', linestyle=':', linewidth=2, label=f'Median Degree ({median_degree:.1f})')
ax1.set_title("Degree Distribution (Linear Scale)", fontsize=13, fontweight='bold', pad=10)
ax1.set_xlabel("Degree (k)", fontsize=11)
ax1.set_ylabel("Probability Density P(k)", fontsize=11)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9)
ax1.grid(True, linestyle='--', alpha=0.5)

# Subplot B: Log-Log Distribution
degree_counts = pd.Series(degrees).value_counts().sort_index()
deg_x = degree_counts.index.values
deg_y = (degree_counts / n_nodes).values
ax2.scatter(deg_x, deg_y, color='#1f77b4', edgecolors='#0d47a1', alpha=0.7, s=28, label='Empirical P(k)')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_title("Degree Distribution (Log-Log Scale)", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("Degree (k, log scale)", fontsize=11)
ax2.set_ylabel("P(k) (log scale)", fontsize=11)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9)
ax2.grid(True, which="both", linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig2_degree_distribution.png"), dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 1.3 Network Structure Layout and Clustering Distribution
To provide a clean, readable visual representation without hairball clutter, we visualize:
1. **The Network Structure Layout**: A representative layout of dense core connectivity, with node sizes reflecting degree and colors reflecting local clustering coefficient.
2. **Local Clustering Coefficient Distribution**: A histogram of $C_i$ across all 4,039 nodes, illustrating how triadic closure is distributed across the network.
"""))

cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

# Panel A: Network Structure Layout (core connectivity layout)
core_nodes = [n for n, d in G.degree() if d >= 40]
G_core = G.subgraph(core_nodes)
pos_core = nx.spring_layout(G_core, seed=42, k=0.18, iterations=50)
core_deg = dict(G_core.degree())
clustering_dict = nx.clustering(G)
node_sizes = [core_deg[n] * 0.45 for n in G_core.nodes()]
node_colors = [clustering_dict[n] for n in G_core.nodes()]

nx.draw_networkx_edges(G_core, pos_core, ax=ax1, alpha=0.08, edge_color='#555555', width=0.5)
sc = ax1.scatter([pos_core[n][0] for n in G_core.nodes()],
                 [pos_core[n][1] for n in G_core.nodes()],
                 c=node_colors, cmap='plasma', s=node_sizes, alpha=0.85, edgecolors='none')
ax1.set_title(f"A. Network Structure Layout ({G_core.number_of_nodes()} core nodes, {G_core.number_of_edges()} edges)",
              fontsize=12, fontweight='bold', pad=10)
ax1.axis('off')
cbar1 = plt.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
cbar1.set_label("Clustering Coefficient", fontsize=10)

# Panel B: Local Clustering Coefficient Distribution
all_clustering = list(clustering_dict.values())
ax2.hist(all_clustering, bins=40, color='#6a1b9a', edgecolor='#4a148c', alpha=0.8, density=True)
ax2.axvline(avg_clustering, color='#d62728', linestyle='--', linewidth=2,
            label=f'Mean Clustering (C = {avg_clustering:.4f})')
ax2.set_title("B. Local Clustering Coefficient Distribution", fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel("Clustering Coefficient (C)", fontsize=11)
ax2.set_ylabel("Probability Density", fontsize=11)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig1_network_visualization.png"), dpi=300)
plt.show()
"""))

# Module 2: Network Growth Models
cells.append(nbf.v4.new_markdown_cell("""---
## Module 2: Network Growth Model Comparison

### 2.1 Theoretical Framework
To understand how the real Facebook graph formed, we compare it against two foundational synthetic models parameterized to match the size ($N = 4,039$) and approximate average degree ($\langle k \rangle \approx 43.7$):

1. **Erdős–Rényi (ER) Random Graph Model**:
   - Every pair of vertices has independent edge probability $p$:
     $$p = \\frac{2E}{N(N-1)} \\approx 0.01082$$
   - Degree distribution is Poisson/Binomial: $P(k) = e^{-\\langle k \\rangle} \\frac{\\langle k \\rangle^k}{k!}$.
   - Expected clustering coefficient is very low: $\\mathbb{E}[C_{ER}] = p \\approx 0.0108$.
   - **Hypothesis**: The ER model cannot explain social networks because it lacks both community clustering and heavy-tailed hubs.

2. **Barabási–Albert (BA) Preferential Attachment Model**:
   - Serves as the canonical baseline for preferential attachment ("rich-get-richer" growth): each new node attaches to $m = \\lfloor \\langle k \\rangle / 2 \\rfloor = 22$ existing nodes with probability proportional to their degree:
     $$\\Pi(i) = \\frac{k_i}{\\sum_j k_j}$$
   - Generates a heavy-tailed degree distribution with prominent hubs.
   - Clustering coefficient decays with network size: $C_{BA} \\sim \\frac{(\\ln N)^2}{N}$.
"""))

cells.append(nbf.v4.new_code_cell("""N = G.number_of_nodes()
E = G.number_of_edges()

# Generate comparable Erdős–Rényi graph
p_er = (2.0 * E) / (N * (N - 1))
print(f"Generating Erdős–Rényi G(N={N}, p={p_er:.6f})...")
G_er = nx.erdos_renyi_graph(N, p_er, seed=42)

# Generate comparable Barabási–Albert graph (m = 22)
m_ba = int(round(avg_degree / 2.0))
print(f"Generating Barabási–Albert BA(N={N}, m={m_ba})...")
G_ba = nx.barabasi_albert_graph(N, m_ba, seed=42)

models = {
    "Real Facebook": G,
    "Erdos-Renyi (Random)": G_er,
    "Barabasi-Albert (Preferential Attachment)": G_ba
}

model_rows = []
model_degrees = {}

for name, net in models.items():
    deg = [d for _, d in net.degree()]
    model_degrees[name] = deg
    model_rows.append({
        "Network Model": name,
        "Nodes (N)": net.number_of_nodes(),
        "Edges (E)": net.number_of_edges(),
        "Avg Degree (<k>)": round(np.mean(deg), 2),
        "Max Degree": np.max(deg),
        "Density": round(nx.density(net), 6),
        "Clustering Coeff (C)": round(nx.average_clustering(net), 4),
        "Transitivity (T)": round(nx.transitivity(net), 4),
        "Degree Assortativity (r)": round(nx.degree_assortativity_coefficient(net), 4)
    })

df_models = pd.DataFrame(model_rows)
df_models.to_csv(os.path.join(RESULTS_DIR, "table2_model_comparison.csv"), index=False)
df_models
"""))

cells.append(nbf.v4.new_markdown_cell("""### 2.2 Comparison Visualizations and Analysis
We visualize the degree distribution overlays and key structural properties across the three networks.
"""))

cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

colors = {"Real Facebook": "#1f77b4", "Erdos-Renyi (Random)": "#2ca02c", "Barabasi-Albert (Preferential Attachment)": "#ff7f0e"}
markers = {"Real Facebook": "o", "Erdos-Renyi (Random)": "s", "Barabasi-Albert (Preferential Attachment)": "^"}

# Panel A: Log-Log Degree Distribution Overlay
for name, deg in model_degrees.items():
    s = pd.Series(deg).value_counts().sort_index()
    x = s.index.values
    y = (s / N).values
    ax1.scatter(x, y, color=colors[name], marker=markers[name], alpha=0.75, s=28, label=name)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_title("A. Degree Distribution Comparison (Log-Log)", fontsize=13, fontweight='bold', pad=10)
ax1.set_xlabel("Degree (k, log scale)", fontsize=11)
ax1.set_ylabel("P(k) (log scale)", fontsize=11)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
ax1.grid(True, which="both", linestyle='--', alpha=0.5)

# Panel B: Clustered Bar Chart of Structural Metrics
metrics_to_plot = ["Clustering Coeff (C)", "Transitivity (T)", "Degree Assortativity (r)"]
x = np.arange(len(metrics_to_plot))
width = 0.25

for i, (name, col) in enumerate(colors.items()):
    row = df_models[df_models["Network Model"] == name].iloc[0]
    vals = [row[m] for m in metrics_to_plot]
    ax2.bar(x + i*width, vals, width, label=name, color=col, alpha=0.85, edgecolor='black', linewidth=0.5)

ax2.set_xticks(x + width)
ax2.set_xticklabels(metrics_to_plot, fontsize=10, fontweight='bold')
ax2.set_title("B. Key Structural Metrics Comparison", fontsize=13, fontweight='bold', pad=10)
ax2.set_ylabel("Metric Value", fontsize=11)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.5, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig3_model_comparison.png"), dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 2.3 Key Findings on Network Growth
From the empirical results in Table 2:
1. **Erdős–Rényi failure**: ER exhibits a peaked, narrow binomial degree distribution ($k_{\\max} = 67$) with near-zero clustering ($C = 0.0108$), completely failing to reflect the social dynamics of real humans.
2. **Barabási–Albert preferential attachment**: BA successfully reproduces a heavy-tail degree distribution and hub emergence ($k_{\\max} = 522$), but its clustering coefficient ($C = 0.0382$) is dramatically lower than the real network ($C = 0.6055$).
3. **Hybrid reality of Social Networks**: Real social networks combine preferential attachment (popular individuals attract more links) with strong **triadic closure and homophily** (friends of friends become friends), producing both a hub-dominated structure and high clustering coefficients.
"""))

# Module 3: Structural Anomaly Detection
cells.append(nbf.v4.new_markdown_cell("""---
## Module 3: Structural Anomaly Detection

### 3.1 Feature Extraction and Unsupervised Anomaly Detection
To detect topologically unusual nodes without assuming a parametric distribution, we represent each node $i$ as a 3-dimensional structural feature vector:
$$\\mathbf{x}_i = [k_i, C_i, B_i]^T$$
where:
- $k_i$: Node degree (local connectivity)
- $C_i$: Local clustering coefficient (neighborhood cohesion)
- $B_i$: Approximate betweenness centrality (brokerage role across the global graph, approximated using $k = 150$ pivots)

We implement **Isolation Forest** (`sklearn.ensemble.IsolationForest`) as an unsupervised computational method to identify structural outliers based on these three features. Structural outliers require significantly fewer random splits to isolate and receive lower decision scores.

> **Important Clarification**: Flagged nodes are **purely topological outliers** (e.g., massive hubs, bridge nodes between distinct communities, or isolated cliques). They **must not** be labeled as malicious accounts, bots, or fraudulent actors without behavioral interaction data.
"""))

cells.append(nbf.v4.new_code_cell("""# Compute structural feature matrix
nodes = list(G.nodes())
deg_dict = dict(G.degree())
clust_dict = nx.clustering(G)

print("Computing approximate betweenness centrality (k=150 pivots)...")
t0 = time.time()
bet_dict = nx.betweenness_centrality(G, k=150, seed=42)
print(f"Betweenness centrality computed in {time.time() - t0:.2f}s")

df_features = pd.DataFrame({
    "node_id": nodes,
    "degree": [deg_dict[n] for n in nodes],
    "clustering": [clust_dict[n] for n in nodes],
    "betweenness": [bet_dict[n] for n in nodes]
})

# Fit Isolation Forest (contamination = 1.5% structural outliers)
X = df_features[["degree", "clustering", "betweenness"]].values
iso = IsolationForest(contamination=0.015, random_state=42, n_estimators=100)
df_features["anomaly_label"] = iso.fit_predict(X)  # -1 = outlier, 1 = normal
df_features["anomaly_score"] = iso.decision_function(X)

anomalies = df_features[df_features["anomaly_label"] == -1].copy()
anomalies.sort_values(by="anomaly_score", ascending=True, inplace=True)

anomalies.to_csv(os.path.join(RESULTS_DIR, "table3_structural_anomalies.csv"), index=False)

print(f"Total nodes evaluated: {len(df_features)}")
print(f"Anomalies identified: {len(anomalies)} ({len(anomalies)/len(df_features):.2%})")

# Display top 10 flagged structural anomalies
anomalies.head(10)[["node_id", "degree", "clustering", "betweenness", "anomaly_score"]]
"""))

cells.append(nbf.v4.new_markdown_cell("""### 3.2 Visualizing Structural Outliers
We visualize the separation of normal nodes and structural anomalies in the feature space.
"""))

cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

normal = df_features[df_features["anomaly_label"] == 1]

# Panel A: Degree vs Clustering Coefficient
ax1.scatter(normal["degree"], normal["clustering"], c='#1f77b4', alpha=0.35, s=25, label='Normal Structure')
ax1.scatter(anomalies["degree"], anomalies["clustering"], c='#d62728', alpha=0.9, s=55, edgecolors='black', linewidth=0.5, label='Structural Outlier')
ax1.set_title("A. Degree vs. Clustering Coefficient", fontsize=13, fontweight='bold', pad=10)
ax1.set_xlabel("Degree (k)", fontsize=11)
ax1.set_ylabel("Clustering Coefficient (C)", fontsize=11)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9)
ax1.grid(True, linestyle='--', alpha=0.5)

# Annotate top extreme outliers
for _, row in anomalies.head(4).iterrows():
    ax1.annotate(f"Node {int(row['node_id'])}",
                 (row['degree'], row['clustering']),
                 textcoords="offset points", xytext=(8, -4),
                 fontsize=8.5, fontweight='bold', color='#900C3F')

# Panel B: Betweenness Centrality vs Degree
ax2.scatter(normal["degree"], normal["betweenness"], c='#1f77b4', alpha=0.35, s=25, label='Normal Structure')
ax2.scatter(anomalies["degree"], anomalies["betweenness"], c='#d62728', alpha=0.9, s=55, edgecolors='black', linewidth=0.5, label='Structural Outlier')
ax2.set_title("B. Betweenness Centrality vs. Degree", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("Degree (k)", fontsize=11)
ax2.set_ylabel("Approx Betweenness Centrality", fontsize=11)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9)
ax2.grid(True, linestyle='--', alpha=0.5)

for _, row in anomalies.head(4).iterrows():
    ax2.annotate(f"Node {int(row['node_id'])}",
                 (row['degree'], row['betweenness']),
                 textcoords="offset points", xytext=(8, -4),
                 fontsize=8.5, fontweight='bold', color='#900C3F')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig4_structural_anomalies.png"), dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 3.3 Interpretation of Flagged Outliers
Inspection of the flagged nodes reveals distinct structural archetypes:
1. **Central Connectors (Nodes 107, 1684, 1912, 3437, 0)**: Node 107 has degree 1,045 and controls nearly 50% of all shortest paths ($B_{107} \\approx 0.498$), with low clustering ($C \\approx 0.049$) because its neighbors belong to distinct sub-groups.
2. **Strategic Low-Degree Bridges (e.g., Node 860)**: Has a degree of only 2 and clustering of 0.0, yet exhibits an unusually elevated betweenness centrality ($B_{860} \\approx 0.0505$). It functions as a critical articulation link between disconnected communities.
"""))

# Module 4: Network Resilience Analysis
cells.append(nbf.v4.new_markdown_cell("""---
## Module 4: Network Resilience Analysis (Main Experiment)

### 4.1 Methodology & Node Removal Strategies
Network resilience measures the ability of a system to maintain macroscopic connectivity in the presence of node loss. We simulate three progressive node removal strategies:
1. **Random Node Removal**: Simulates unbiased, stochastic outages (averaged over 10 independent random trials to compute mean and standard deviation).
2. **Targeted Hub Removal (Degree-based)**: Nodes removed in descending order of initial degree $k_i$ (systematic elimination of central hubs).
3. **Targeted Bridge Removal (Betweenness-based)**: Nodes removed in descending order of initial betweenness centrality $B_i$ (systematic elimination of bridge bottlenecks).

We remove nodes in increments of 5% up to 30% of the initial network ($f \\in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]$).
At each step, we measure the **Relative Size of the Largest Connected Component (LCC)**:
$$S(f) = \\frac{|LCC(f)|}{N_0}$$
where $N_0 = 4,039$. Fixed initial rankings are used to keep computation manageable.
"""))

cells.append(nbf.v4.new_code_cell("""N0 = G.number_of_nodes()
fractions = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

# Pre-ranked lists based on initial intact network properties
degrees_dict = dict(G.degree())
deg_ranked = sorted(degrees_dict, key=degrees_dict.get, reverse=True)
bet_ranked = sorted(bet_dict, key=bet_dict.get, reverse=True)

resilience_data = []

print("Executing resilience experiments across removal fractions...")

for f in fractions:
    num_remove = int(f * N0)

    # 1. Random Removal (10 runs)
    rand_lccs = []
    for trial in range(10):
        rng = random.Random(42 + trial * 100)
        removed = set(rng.sample(list(G.nodes()), num_remove))
        G_temp = G.copy()
        G_temp.remove_nodes_from(removed)
        if G_temp.number_of_nodes() > 0:
            rand_lccs.append(len(max(nx.connected_components(G_temp), key=len)) / N0)
        else:
            rand_lccs.append(0.0)

    # 2. Targeted Hub Removal (Degree-based)
    removed_deg = set(deg_ranked[:num_remove])
    G_deg = G.copy()
    G_deg.remove_nodes_from(removed_deg)
    deg_lcc = len(max(nx.connected_components(G_deg), key=len)) / N0 if G_deg.number_of_nodes() > 0 else 0.0

    # 3. Targeted Bridge Removal (Betweenness-based)
    removed_bet = set(bet_ranked[:num_remove])
    G_bet = G.copy()
    G_bet.remove_nodes_from(removed_bet)
    bet_lcc = len(max(nx.connected_components(G_bet), key=len)) / N0 if G_bet.number_of_nodes() > 0 else 0.0

    resilience_data.append({
        "Fraction Removed (f)": f"{f:.2f}",
        "Nodes Removed": num_remove,
        "Random Removal (Mean LCC/N0)": round(np.mean(rand_lccs), 4),
        "Random Removal (Std Dev)": round(np.std(rand_lccs), 4),
        "Targeted Hub Removal (LCC/N0)": round(deg_lcc, 4),
        "Targeted Bridge Removal (LCC/N0)": round(bet_lcc, 4)
    })

df_resilience = pd.DataFrame(resilience_data)
df_resilience.to_csv(os.path.join(RESULTS_DIR, "table4_resilience_analysis.csv"), index=False)
df_resilience
"""))

cells.append(nbf.v4.new_markdown_cell("""### 4.2 Network Resilience Curves
We plot the relative LCC size as a function of the fraction of nodes removed.
"""))

cells.append(nbf.v4.new_code_cell("""f_vals = [float(r["Fraction Removed (f)"]) * 100 for r in resilience_data]
rand_means = [r["Random Removal (Mean LCC/N0)"] for r in resilience_data]
rand_stds = [r["Random Removal (Std Dev)"] for r in resilience_data]
deg_lccs = [r["Targeted Hub Removal (LCC/N0)"] for r in resilience_data]
bet_lccs = [r["Targeted Bridge Removal (LCC/N0)"] for r in resilience_data]

plt.figure(figsize=(10, 6.5), dpi=300)
plt.plot(f_vals, rand_means, 'o-', color='#2ca02c', linewidth=2.5, markersize=7, label='Random Node Removal (Avg 10 runs)')
plt.fill_between(f_vals, np.array(rand_means) - np.array(rand_stds), np.array(rand_means) + np.array(rand_stds),
                 color='#2ca02c', alpha=0.18, label='Random Node Removal (±1 Std Dev)')
plt.plot(f_vals, deg_lccs, 's--', color='#ff7f0e', linewidth=2.5, markersize=7, label='Targeted Hub Removal (Degree-based)')
plt.plot(f_vals, bet_lccs, '^-.', color='#d62728', linewidth=2.5, markersize=8, label='Targeted Bridge Removal (Betweenness-based)')

plt.axhline(0.5, color='#999999', linestyle=':', alpha=0.7, label='50% Connectivity Threshold')
plt.title("Network Resilience: Relative Largest Connected Component Under Node Removal", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Fraction of Nodes Removed (%)", fontsize=11)
plt.ylabel("Relative LCC Size (|LCC| / N₀)", fontsize=11)
plt.xticks(f_vals, [f"{int(v)}%" for v in f_vals], fontsize=10)
plt.yticks(np.arange(0.0, 1.1, 0.1), [f"{v:.1f}" for v in np.arange(0.0, 1.1, 0.1)], fontsize=10)
plt.ylim(-0.02, 1.05)
plt.xlim(-0.5, 30.5)
plt.legend(frameon=True, facecolor='white', framealpha=0.92, fontsize=10, loc='center right')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig5_network_resilience.png"), dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 4.3 Resilience Insights and Fragmentation Dynamics
The empirical curves demonstrate a fundamental principle in network science:
1. **Extreme Robustness to Random Failure**: Under random removal, even after losing 30% of all nodes, the network retains an LCC of **66.36%**. This occurs because the vast majority of nodes have low degree, meaning random failures rarely hit the structural backbone.
2. **Vulnerability to Hub Removal**: Removing the top 15% to 30% hubs steadily degrades the network ($S = 0.7017$ at 15%, dropping to $0.4008$ at 30%).
3. **Catastrophic Fragility to Bridge Removal**: Removing merely **5% of the highest-betweenness nodes causes immediate network collapse**, shrinking the LCC from 100% to **29.96%**! At 10% removal, it drops to **21.54%**.
   - *Why does bridge removal fragment the network so much faster than hub removal?*
   High-degree hubs are predominantly local to dense community clusters. In contrast, the nodes with highest betweenness centrality act as the **inter-community bridges (bottlenecks)**. Eliminating betweenness bridges instantly severs the global pathways between clusters, fragmenting the network into isolated islands.
"""))

# Module 5: Information Diffusion Simulation
cells.append(nbf.v4.new_markdown_cell("""---
## Module 5: Information Diffusion Simulation (Independent Cascade)

### 5.1 Independent Cascade (IC) Model Mechanics
To understand how structural topology and node centrality govern information transmission, we simulate cascade behavior under different seed-selection strategies using the **Independent Cascade (IC) Model** (Kempe et al., 2003):
- **Initialization**: A single seed node $s$ is activated at $t = 0$; all other nodes are inactive.
- **Propagation**: At time step $t$, each newly activated node $u$ has a single chance to activate each inactive neighbor $v$ with independent probability $p = 0.03$.
- **Termination**: The process runs until no newly activated nodes emerge.

We compare three distinct operational scenarios:
1. **Scenario 1**: Random starting seed node in the intact network.
2. **Scenario 2**: High-degree hub seed (Node 107) in the intact network.
3. **Scenario 3**: High-degree seed in the degraded network (after 10% targeted hub removal).

We run **40 simulations per scenario** using reproducible pseudo-random seeds.

> **Clarification**: These are **computational simulations** of cascade dynamics under the Independent Cascade model, not observations of empirical Facebook post histories.
"""))

cells.append(nbf.v4.new_code_cell("""def simulate_independent_cascade(graph, seed, p=0.03, rng=None):
    if rng is None:
        rng = random.Random()

    active = {seed}
    newly_active = {seed}
    step_history = [1]

    while newly_active:
        next_newly_active = set()
        for u in newly_active:
            for v in graph.neighbors(u):
                if v not in active:
                    if rng.random() < p:
                        next_newly_active.add(v)
        active.update(next_newly_active)
        newly_active = next_newly_active
        step_history.append(len(active))

    return len(active), len(step_history) - 1, step_history

p_cascade = 0.03
n_simulations = 40

# Identify seeds
top_hub_seed = deg_ranked[0]  # Node 107

# Create degraded graph (10% targeted hub removal)
num_degrade = int(0.10 * N0)
G_degraded = G.copy()
G_degraded.remove_nodes_from(deg_ranked[:num_degrade])
deg_degraded_dict = dict(G_degraded.degree())
top_hub_degraded = max(deg_degraded_dict, key=deg_degraded_dict.get)

scenarios = {
    "Random Starting Node": {"graph": G, "type": "random"},
    "Top Hub (Intact Network)": {"graph": G, "type": "hub", "seed": top_hub_seed},
    "Top Hub (Degraded Network, 10% Removal)": {"graph": G_degraded, "type": "degraded_hub", "seed": top_hub_degraded}
}

diff_results = []
sample_trajectories = {}

for name, cfg in scenarios.items():
    spreads = []
    durations = []
    trajectories = []

    print(f"Executing {n_simulations} cascade trials for: {name}...")
    for i in range(n_simulations):
        rng = random.Random(1000 + i)
        seed_node = rng.choice(list(cfg["graph"].nodes())) if cfg["type"] == "random" else cfg["seed"]
        spread, steps, history = simulate_independent_cascade(cfg["graph"], seed_node, p=p_cascade, rng=rng)
        spreads.append(spread)
        durations.append(steps)
        if i < 5:
            trajectories.append(history)

    mean_s = np.mean(spreads)
    std_s = np.std(spreads)
    mean_steps = np.mean(durations)
    frac_n0 = (mean_s / N0) * 100.0

    diff_results.append({
        "Scenario": name,
        "Target Graph Nodes": cfg["graph"].number_of_nodes(),
        "Seed Strategy": "Random Node" if cfg["type"] == "random" else f"Node {cfg['seed']}",
        "Simulations": n_simulations,
        "Mean Spread (Nodes)": round(mean_s, 2),
        "Std Dev Spread": round(std_s, 2),
        "Fraction of N0 Reached (%)": round(frac_n0, 2),
        "Mean Cascade Steps": round(mean_steps, 2)
    })
    sample_trajectories[name] = trajectories

df_diff = pd.DataFrame(diff_results)
df_diff.to_csv(os.path.join(RESULTS_DIR, "table5_diffusion_simulation.csv"), index=False)
df_diff
"""))

cells.append(nbf.v4.new_markdown_cell("""### 5.2 Diffusion Simulation Visualizations
We plot the average network reach across strategies and the step-by-step cascade progression curves.
"""))

cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# Panel A: Bar Chart of Mean Spread Fraction
labels = ["Random Node\\n(Intact)", "Top Hub Node 107\\n(Intact)", "Top Hub Node\\n(Degraded Net 10%)"]
means = df_diff["Fraction of N0 Reached (%)"].values
stds = [(s / N0) * 100.0 for s in df_diff["Std Dev Spread"].values]
colors = ['#1f77b4', '#2ca02c', '#d62728']

bars = ax1.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor='black', linewidth=0.7)
ax1.set_title("A. Average Information Reach (% of Original Network)", fontsize=13, fontweight='bold', pad=10)
ax1.set_ylabel("Original Network Reached (%)", fontsize=11)
ax1.set_ylim(0, max(means + stds) * 1.25)
ax1.grid(True, linestyle='--', alpha=0.5, axis='y')

for bar in bars:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., h + 0.8, f"{h:.1f}%",
             ha='center', va='bottom', fontsize=11, fontweight='bold')

# Panel B: Step Progression Curves
for name, histories in sample_trajectories.items():
    col = '#1f77b4' if 'Random' in name else ('#2ca02c' if 'Intact' in name else '#d62728')
    hist = max(histories, key=len)
    ax2.plot(range(len(hist)), hist, marker='o', linewidth=2, color=col, label=name)

ax2.set_title("B. Independent Cascade Progression Over Steps", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("Diffusion Step (t)", fontsize=11)
ax2.set_ylabel("Cumulative Active Nodes", fontsize=11)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig6_information_diffusion.png"), dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### 5.3 Diffusion Results Analysis
1. **Diffusion from Structurally Important Nodes**: In the intact network, initiating a cascade from the top hub (Node 107) reaches an average of **1,091 nodes (27.01% of the network)** in 19.2 steps. By contrast, a random seed reaches only **403 nodes (9.98%)** with high variance.
2. **Impact of Structural Damage on Spreading**: In the degraded network (10% targeted hub removal), initiating a cascade from the highest remaining hub reaches only **21.8 nodes (0.54% of the original network)**.
3. **Synthesis**: Network structural connectivity directly dictates dynamic diffusion capacity. Removing central hubs dismantles transmission bridges, confining information cascades into small local components.
"""))

# Cell: Conclusion & Deliverables Summary
cells.append(nbf.v4.new_markdown_cell("""---
## 6. Project Synthesis & Conclusion

This mini-project investigated network structure, growth dynamics, structural outliers, topological resilience, and information spreading on the Stanford SNAP Facebook Combined Ego dataset.

### Summary of Key Findings:
| Module | Core Insight | Key Numerical Evidence |
| :--- | :--- | :--- |
| **1. Topology** | High clustering and heavy-tail hub structure | $N=4,039$, $E=88,234$, $\langle k \rangle = 43.69$, $C=0.6055$, $k_{\\max}=1,045$ |
| **2. Growth Models** | Social networks require both preferential attachment and triadic closure | Real $C=0.6055$ vs ER $C=0.0108$ vs BA $C=0.0382$ |
| **3. Anomalies** | Isolation Forest identifies key structural super-hubs and bridges | 61 outliers identified (1.51%), Node 107 betweenness $\\approx 0.498$ |
| **4. Resilience** | Extreme robustness to random failure, extreme fragility to bridge removal | At $f=0.05$: Random LCC = 94.33%, Hub Removal = 92.82%, Bridge Removal = 29.96% |
| **5. Diffusion** | Information spread collapses precipitously in structurally degraded graphs | Hub in intact network reaches 27.01%; Hub in degraded network reaches 0.54% |

All figures and CSV tables are preserved in the `results/` directory.
"""))

nb.cells = cells

# Save notebook
notebook_path = "Network_Resilience_Analysis.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook generated successfully: {notebook_path}")
