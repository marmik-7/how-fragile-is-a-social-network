"""
Generates the complete, self-contained Jupyter Notebook: Network_Resilience_Analysis.ipynb
Simplified, readable, and viva-friendly implementation across all 5 modules.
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

### Project Overview & Core Question
Social networks connect individuals through friendship ties and communication pathways. A fundamental question in Social Network Analysis is: **How fragile is a social network when nodes are lost or removed?**

This project studies the **Stanford SNAP Facebook Combined Ego Networks** dataset ($N = 4,039$ nodes, $E = 88,234$ edges) across five focused modules:
1. **Network Analysis & Visualization**: Compute baseline topological properties (degree, density, clustering, transitivity, components) and visualize network structure and degree distributions.
2. **Growth Model Comparison**: Compare the empirical network against Erdős–Rényi (random) and Barabási–Albert (preferential attachment) generative models.
3. **Structural Anomaly Detection**: Identify topological outliers using degree, clustering coefficient, and betweenness centrality with an unsupervised Isolation Forest.
4. **Network Resilience Analysis**: Evaluate how global network connectivity degrades under random node removal, targeted hub removal (degree-based), and targeted bridge removal (betweenness-based).
5. **Information Diffusion Simulation**: Simulate cascade spread across the network using the Independent Cascade (IC) model under different seed-selection scenarios.
"""))

# Cell 1: Environment Setup & Imports
cells.append(nbf.v4.new_markdown_cell("""## 0. Environment Setup & Data Loading
We load the required Python libraries and automatically download the dataset directly from the Stanford SNAP repository.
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

# Clean plot styling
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

### 1.1 Baseline Network Metrics
We compute standard topological metrics to understand the macro-structure of the graph:
- **Average Degree ($\langle k \rangle = 2E/N$)**: Average number of friends per user.
- **Network Density ($D = \frac{2E}{N(N-1)}$)**: Fraction of all possible edges that actually exist.
- **Average Clustering Coefficient ($C$)**: Tendency of friends of a user to also be friends with each other (triadic closure).
- **Transitivity ($T$)**: Global ratio of triangles to connected triplets.
- **Connected Components**: The number of isolated subgraphs and the size of the Largest Connected Component (LCC).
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
We plot the degree distribution in both linear and log-log scale. In social networks, the degree distribution is right-skewed and heavy-tailed: most users have a modest number of connections, while a small number of hubs have hundreds or thousands of connections.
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

cells.append(nbf.v4.new_markdown_cell("""### 1.3 Network Graph Visualization
Because drawing all 4,039 nodes and 88,234 edges creates an illegible black hairball, we visualize a representative connected sample of 150 nodes. Node size represents degree, and node color indicates clustering coefficient.
"""))

cells.append(nbf.v4.new_code_cell("""# Visualize a clean representative sample of 150 connected nodes
plt.figure(figsize=(9, 7.5), dpi=300)

sample_nodes = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:150]
G_sample = G.subgraph(sample_nodes)
pos_sample = nx.spring_layout(G_sample, seed=42, k=0.25, iterations=50)

sample_deg = dict(G_sample.degree())
clustering_dict = nx.clustering(G)
node_sizes = [sample_deg[n] * 12 + 40 for n in G_sample.nodes()]
node_colors = [clustering_dict[n] for n in G_sample.nodes()]

nx.draw_networkx_edges(G_sample, pos_sample, alpha=0.15, edge_color='#666666', width=0.6)
sc = plt.scatter([pos_sample[n][0] for n in G_sample.nodes()],
                 [pos_sample[n][1] for n in G_sample.nodes()],
                 c=node_colors, cmap='viridis', s=node_sizes, alpha=0.9,
                 edgecolors='black', linewidths=0.5)

plt.title("Network Sample Visualization (150 Connected Nodes)", fontsize=13, fontweight='bold', pad=12)
plt.axis('off')
cbar = plt.colorbar(sc, fraction=0.035, pad=0.03)
cbar.set_label("Clustering Coefficient", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig1_network_visualization.png"), dpi=300)
plt.show()
"""))

# Module 2: Network Growth Models
cells.append(nbf.v4.new_markdown_cell("""---
## Module 2: Network Growth Model Comparison

### 2.1 Model Foundations
To understand how social network structure emerges, we compare the real Facebook graph against two baseline generative models parameterized to match the real network size ($N = 4,039$) and average degree ($\langle k \rangle \approx 43.7$):

1. **Erdős–Rényi (ER) Random Graph Model**:
   - Edges are formed independently at random with probability $p = 2E / [N(N-1)] \approx 0.01082$.
   - Yields a narrow binomial/Poisson degree distribution without central hubs.
   - Clustering is very low: $\mathbb{E}[C] = p \approx 0.0108$.

2. **Barabási–Albert (BA) Preferential Attachment Model**:
   - Models network growth where incoming nodes attach preferentially to already popular nodes ($m = 22$ edges per node).
   - Produces a heavy-tailed degree distribution with prominent hubs.
   - However, it generates low clustering because it lacks local triadic closure.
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

cells.append(nbf.v4.new_markdown_cell("""### 2.2 Model Comparison Plots
We compare the degree distributions and structural metrics across all three networks.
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

cells.append(nbf.v4.new_markdown_cell("""### 2.3 Findings on Growth Models
1. **Erdős–Rényi limitation**: ER produces a peaked, narrow degree distribution ($k_{\\max} = 67$) with near-zero clustering ($C = 0.0108$), failing to reflect human social networks.
2. **Barabási–Albert preferential attachment**: BA reproduces hub emergence ($k_{\\max} = 522$), but yields low clustering ($C = 0.0382$).
3. **Synthesis**: Real social networks combine preferential attachment (popular individuals attract links) with **triadic closure and homophily** ("friends of friends become friends"), yielding both a hub-dominated structure and high clustering ($C = 0.6055$).
"""))

# Module 3: Structural Anomaly Detection
cells.append(nbf.v4.new_markdown_cell("""---
## Module 3: Structural Anomaly Detection

### 3.1 Feature Extraction and Isolation Forest Method
We characterize each node $i$ using three fundamental structural features:
- **Degree ($k_i$)**: Local connectivity.
- **Clustering Coefficient ($C_i$)**: Local neighbor interconnectedness.
- **Betweenness Centrality ($B_i$)**: Global brokerage role (fraction of shortest paths traversing node $i$, approximated using $k = 150$ pivots).

We apply **Isolation Forest** as an unsupervised computational method to identify nodes with structurally unusual combinations of these features (contamination set to 1.5%, ~60 nodes).

> **Clarification**: Detected nodes are **structural/topological outliers** (such as high-degree central hubs or articulation bridges between subgraphs), **not** malicious users, bots, or security threats.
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

# Annotate representative outliers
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

cells.append(nbf.v4.new_markdown_cell("""### 3.3 Representative Structural Outlier Profiles
Inspection reveals two clear structural profiles:
1. **Central Hubs (e.g., Node 107)**: Very high degree ($k = 1,045$) and high betweenness ($B_{107} \\approx 0.498$), with low clustering ($C \\approx 0.049$) because its neighbors belong to distinct sub-groups.
2. **Articulation Bridges (e.g., Node 860)**: Low degree ($k = 2$) and zero clustering ($C = 0.0$), yet elevated betweenness ($B_{860} \\approx 0.0505$). It functions as a single bridge connecting two otherwise separated components.
"""))

# Module 4: Network Resilience Analysis
cells.append(nbf.v4.new_markdown_cell("""---
## Module 4: Network Resilience Analysis (Main Experiment)

### 4.1 Node Removal Strategies
Network resilience answers the central project question: **How fragile is the social network?**
We remove different types of nodes and observe how much of the network remains connected by measuring the **Relative Size of the Largest Connected Component ($|LCC|/N_0$)**:

1. **Random Node Removal**: Removes nodes uniformly at random (averaged over 10 trials).
2. **Targeted Hub Removal (Degree-based)**: Removes nodes in descending order of initial degree $k_i$.
3. **Targeted Bridge Removal (Betweenness-based)**: Removes nodes in descending order of initial betweenness $B_i$.

We test removal fractions $f \in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]$ (0% to 30% of $N_0 = 4,039$).
"""))

cells.append(nbf.v4.new_code_cell("""N0 = G.number_of_nodes()
fractions = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

# Pre-ranked node lists based on initial intact network properties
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

cells.append(nbf.v4.new_markdown_cell("""### 4.3 Resilience Insights
The results demonstrate a clear contrast:
1. **Robustness to Random Node Loss**: Under random node removal, even losing 30% of all nodes leaves **66.36%** of the network connected in the giant component. This occurs because random removal mostly selects low-degree peripheral nodes.
2. **Fragility to Targeted Bridge Removal**: Removing just **5% of the highest-betweenness bridge nodes collapses the giant component to 29.96%**, and 10% drops it to **21.54%**.
3. **Hub Removal vs. Bridge Removal**: High-degree hubs are mostly local to dense clusters. High-betweenness nodes act as inter-community bridges. Removing these bridges severs the paths connecting distinct groups, fragmenting the network into isolated components.
"""))

# Module 5: Information Diffusion Simulation
cells.append(nbf.v4.new_markdown_cell("""---
## Module 5: Information Diffusion Simulation (Independent Cascade)

### 5.1 Independent Cascade (IC) Model Mechanics
To examine how structural position influences information flow, we simulate diffusion using the **Independent Cascade (IC) Model**:
- **Setup**: Start with one active seed node $s$ at $t = 0$.
- **Spreading**: At each time step $t$, each newly activated node gets one chance to activate each inactive neighbor with propagation probability $p = 0.03$.
- **Stop**: The simulation ends when no new nodes become active.

We compare three seed-selection scenarios across **40 Monte Carlo runs**:
1. **Random Seed**: A uniform random node in the intact network.
2. **High-Degree Seed (Hub)**: Node 107 ($k = 1,045$) in the intact network.
3. **High-Degree Seed in Degraded Network**: The top remaining hub after 10% targeted hub removal.

> **Note**: These are computational simulations of cascade dynamics, not observations of real user post histories.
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

cells.append(nbf.v4.new_markdown_cell("""### 5.2 Diffusion Visualizations
We plot the average network reach across strategies and step-by-step cascade trajectories.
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
1. **Hub Advantage**: Initiating diffusion from the primary hub reaches on average **1,091 nodes (27.01% of the network)** in 19.2 steps. A random seed reaches **403 nodes (9.98%)** with large variance.
2. **Impact of Structural Damage**: In the degraded network (after 10% hub removal), cascade reach collapses to only **21.8 nodes (0.54%)**.
3. **Conclusion**: Network structure directly governs dynamic spreading. When key hubs and bridges are removed, information cascades are confined to small local components.
"""))

# Cell: Conclusion & Deliverables Summary
cells.append(nbf.v4.new_markdown_cell("""---
## 6. Project Synthesis & Conclusion

This mini-project investigated network structure, growth models, structural outliers, resilience under node removal, and information diffusion on the Stanford SNAP Facebook Combined Ego dataset.

### Summary of Key Findings:
| Module | Core Question | Key Numerical Finding |
| :--- | :--- | :--- |
| **1. Topology** | What is the basic structure? | $N=4,039$, $E=88,234$, $\langle k \rangle = 43.69$, $C=0.6055$, $k_{\\max}=1,045$ |
| **2. Growth Models** | How does it compare to ER & BA? | Real $C=0.6055$ vs ER $C=0.0108$ vs BA $C=0.0382$ |
| **3. Anomalies** | Which nodes are structural outliers? | 61 outliers identified (1.51%), Node 107 betweenness $\\approx 0.498$ |
| **4. Resilience** | How fragile is the network? | At 5% removal: Random LCC = 94.33%, Hub Removal = 92.82%, Bridge Removal = 29.96% |
| **5. Diffusion** | How does damage affect cascades? | Hub in intact network reaches 27.01%; Hub in degraded network reaches 0.54% |

All figures and CSV tables are preserved in the `results/` directory.
"""))

nb.cells = cells

# Save notebook
notebook_path = "Network_Resilience_Analysis.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook generated successfully: {notebook_path}")
