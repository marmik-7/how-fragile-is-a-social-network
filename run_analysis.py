"""
Social Network Analysis (SNA) Mini-Project
Title: How Fragile Is a Social Network? A Study of Network Structure, Growth, Anomalies, and Resilience
Dataset: Stanford SNAP Facebook Combined Ego Networks (4,039 nodes, 88,234 edges)

This script executes all 5 modules:
- Module 1: Network Analysis and Visualization
- Module 2: Network Growth Model Comparison (Real vs Erdős–Rényi vs Barabási–Albert)
- Module 3: Structural Anomaly Detection (Isolation Forest)
- Module 4: Network Resilience Analysis (Random vs Degree vs Betweenness attack)
- Module 5: Information Diffusion Simulation (Independent Cascade model)
"""

import os
import sys
import gzip
import json
import time
import random
import urllib.request
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# Ensure Windows console handles UTF-8 cleanly
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Configure aesthetic matplotlib defaults
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#eeeeee'
plt.rcParams['grid.linestyle'] = '--'

DATA_DIR = "data"
RESULTS_DIR = "results"
DATA_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
DATA_FILE = os.path.join(DATA_DIR, "facebook_combined.txt.gz")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# STEP 0: Download and Load Dataset
# ==========================================
def load_dataset():
    if not os.path.exists(DATA_FILE):
        print(f"Downloading dataset from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Download complete.")
    else:
        print(f"Dataset already exists at {DATA_FILE}")

    print("Loading graph into NetworkX...")
    with gzip.open(DATA_FILE, 'rt') as f:
        G = nx.read_edgelist(f, nodetype=int)
    print(f"Loaded graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G


# ==========================================
# MODULE 1: Network Analysis and Visualization
# ==========================================
def module_1_network_analysis(G):
    print("\n" + "="*50)
    print("MODULE 1: Network Analysis and Visualization")
    print("="*50)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    avg_degree = np.mean(degrees)
    max_degree = np.max(degrees)
    min_degree = np.min(degrees)
    median_degree = np.median(degrees)
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)
    transitivity = nx.transitivity(G)
    n_components = nx.number_connected_components(G)
    largest_cc = max(nx.connected_components(G), key=len)
    lcc_size = len(largest_cc)
    lcc_fraction = lcc_size / n_nodes

    stats = {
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
            f"{lcc_fraction:.4%}"
        ]
    }
    df_stats = pd.DataFrame(stats)
    summary_csv_path = os.path.join(RESULTS_DIR, "table1_network_summary.csv")
    df_stats.to_csv(summary_csv_path, index=False)
    print(df_stats.to_string(index=False))

    # --- Plot 1: Degree Distribution ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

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
    fig2_path = os.path.join(RESULTS_DIR, "fig2_degree_distribution.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"Saved: {fig2_path}")

    # --- Plot 2: Network Visualization ---
    # The Facebook dataset is a union of 10 ego networks. Directly plotting all 88,234 edges creates a solid black blob.
    # An academically rigorous, readable presentation shows:
    # 1. Macro Core Backbone: k-core subgraph (k >= 35) showing the interconnected ego-hub structure.
    # 2. Micro Ego Network: 1-hop neighborhood of primary ego node (Node 107) colored by clustering.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), dpi=300)

    # Panel A: Core Backbone (k-core decomposition, k=35)
    kcore = nx.k_core(G, k=35)
    core_degrees = dict(kcore.degree())
    pos_core = nx.spring_layout(kcore, seed=42, k=0.18, iterations=50)
    node_sizes = [core_degrees[n] * 0.4 for n in kcore.nodes()]
    clustering_dict = nx.clustering(kcore)
    node_colors = [clustering_dict[n] for n in kcore.nodes()]

    nx.draw_networkx_edges(kcore, pos_core, ax=ax1, alpha=0.08, edge_color='#555555', width=0.5)
    sc = ax1.scatter([pos_core[n][0] for n in kcore.nodes()],
                     [pos_core[n][1] for n in kcore.nodes()],
                     c=node_colors, cmap='plasma', s=node_sizes, alpha=0.85, edgecolors='none')
    ax1.set_title(f"A. Network Core Backbone (35-Core Subgraph: {kcore.number_of_nodes()} nodes, {kcore.number_of_edges()} edges)",
                  fontsize=12, fontweight='bold', pad=10)
    ax1.axis('off')
    cbar1 = plt.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
    cbar1.set_label("Clustering Coefficient", fontsize=10)

    # Panel B: Ego Network of Node 107 (Top central hub)
    ego_node = 107
    ego_graph = nx.ego_graph(G, ego_node, radius=1)
    pos_ego = nx.spring_layout(ego_graph, seed=42, k=0.22, iterations=40)
    ego_deg = dict(ego_graph.degree())
    ego_sizes = [40 if n != ego_node else 250 for n in ego_graph.nodes()]
    ego_color_vals = ['#d62728' if n == ego_node else '#1f77b4' for n in ego_graph.nodes()]

    nx.draw_networkx_edges(ego_graph, pos_ego, ax=ax2, alpha=0.06, edge_color='#777777', width=0.4)
    ax2.scatter([pos_ego[n][0] for n in ego_graph.nodes()],
                [pos_ego[n][1] for n in ego_graph.nodes()],
                c=ego_color_vals, s=ego_sizes, alpha=0.75, edgecolors='white', linewidths=0.3)
    ax2.set_title(f"B. Ego Network of Primary Hub (Node {ego_node}: {ego_graph.number_of_nodes()} nodes, {ego_graph.number_of_edges()} edges)",
                  fontsize=12, fontweight='bold', pad=10)
    ax2.axis('off')

    plt.tight_layout()
    fig1_path = os.path.join(RESULTS_DIR, "fig1_network_visualization.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Saved: {fig1_path}")

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "avg_degree": avg_degree,
        "median_degree": median_degree,
        "max_degree": max_degree,
        "density": density,
        "avg_clustering": avg_clustering,
        "transitivity": transitivity
    }


# ==========================================
# MODULE 2: Network Growth Model Comparison
# ==========================================
def module_2_growth_models(G, m1_stats):
    print("\n" + "="*50)
    print("MODULE 2: Network Growth Model Comparison")
    print("="*50)

    N = G.number_of_nodes()
    E = G.number_of_edges()
    avg_k = m1_stats["avg_degree"]

    # Erdos-Renyi random graph: G(N, p) where p = 2E / (N*(N-1))
    p_er = (2.0 * E) / (N * (N - 1))
    print(f"Generating Erdos-Renyi G({N}, p={p_er:.6f})...")
    G_er = nx.erdos_renyi_graph(N, p_er, seed=42)

    # Barabasi-Albert preferential attachment: m edges per new node
    # Target average degree ~ 2m -> m = round(avg_k / 2) = 22
    m_ba = int(round(avg_k / 2.0))
    print(f"Generating Barabasi-Albert graph BA({N}, m={m_ba})...")
    G_ba = nx.barabasi_albert_graph(N, m_ba, seed=42)

    networks = {
        "Real Facebook": G,
        "Erdos-Renyi (Random)": G_er,
        "Barabasi-Albert (Scale-Free)": G_ba
    }

    comparison_data = []
    deg_distributions = {}

    for name, net in networks.items():
        deg = [d for _, d in net.degree()]
        deg_distributions[name] = deg
        c = nx.average_clustering(net)
        d = nx.density(net)
        t = nx.transitivity(net)
        assortativity = nx.degree_assortativity_coefficient(net)
        max_k = np.max(deg)
        avg_deg = np.mean(deg)

        comparison_data.append({
            "Network Model": name,
            "Nodes (N)": net.number_of_nodes(),
            "Edges (E)": net.number_of_edges(),
            "Avg Degree (<k>)": round(avg_deg, 2),
            "Max Degree": max_k,
            "Density": round(d, 6),
            "Clustering Coeff (C)": round(c, 4),
            "Transitivity (T)": round(t, 4),
            "Degree Assortativity (r)": round(assortativity, 4)
        })

    df_comp = pd.DataFrame(comparison_data)
    comp_csv_path = os.path.join(RESULTS_DIR, "table2_model_comparison.csv")
    df_comp.to_csv(comp_csv_path, index=False)
    print(df_comp.to_string(index=False))

    # --- Plot: Model Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Panel A: Degree Distribution Overlay (Log-Log)
    colors = {"Real Facebook": "#1f77b4", "Erdos-Renyi (Random)": "#2ca02c", "Barabasi-Albert (Scale-Free)": "#ff7f0e"}
    markers = {"Real Facebook": "o", "Erdos-Renyi (Random)": "s", "Barabasi-Albert (Scale-Free)": "^"}

    for name, deg in deg_distributions.items():
        s = pd.Series(deg).value_counts().sort_index()
        x = s.index.values
        y = (s / N).values
        ax1.scatter(x, y, color=colors[name], marker=markers[name], alpha=0.7, s=26, label=name)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_title("A. Degree Distribution Comparison (Log-Log)", fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel("Degree (k, log scale)", fontsize=11)
    ax1.set_ylabel("P(k) (log scale)", fontsize=11)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    ax1.grid(True, which="both", linestyle='--', alpha=0.5)

    # Panel B: Key Structural Metrics Comparison (Bar Chart)
    metrics_to_plot = ["Clustering Coeff (C)", "Transitivity (T)", "Degree Assortativity (r)"]
    x = np.arange(len(metrics_to_plot))
    width = 0.25

    for i, (name, col) in enumerate(colors.items()):
        row = df_comp[df_comp["Network Model"] == name].iloc[0]
        vals = [row[m] for m in metrics_to_plot]
        ax2.bar(x + i*width, vals, width, label=name, color=col, alpha=0.85, edgecolor='black', linewidth=0.5)

    ax2.set_xticks(x + width)
    ax2.set_xticklabels(metrics_to_plot, fontsize=10, fontweight='bold')
    ax2.set_title("B. Structural Metrics Comparison", fontsize=13, fontweight='bold', pad=10)
    ax2.set_ylabel("Metric Value", fontsize=11)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')

    plt.tight_layout()
    fig3_path = os.path.join(RESULTS_DIR, "fig3_model_comparison.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"Saved: {fig3_path}")

    return df_comp


# ==========================================
# MODULE 3: Structural Anomaly Detection
# ==========================================
def module_3_anomaly_detection(G):
    print("\n" + "="*50)
    print("MODULE 3: Structural Anomaly Detection")
    print("="*50)

    nodes = list(G.nodes())
    degrees = dict(G.degree())
    clustering = nx.clustering(G)

    print("Computing approximate betweenness centrality (k=150 pivots)...")
    t0 = time.time()
    betweenness = nx.betweenness_centrality(G, k=150, seed=42)
    print(f"Betweenness centrality computed in {time.time() - t0:.2f}s")

    # Build feature DataFrame
    df_features = pd.DataFrame({
        "node_id": nodes,
        "degree": [degrees[n] for n in nodes],
        "clustering": [clustering[n] for n in nodes],
        "betweenness": [betweenness[n] for n in nodes]
    })

    # Train Isolation Forest
    # Contamination = 0.015 (top 1.5% structural outliers, ~60 nodes)
    X = df_features[["degree", "clustering", "betweenness"]].values
    iso = IsolationForest(contamination=0.015, random_state=42, n_estimators=100)
    df_features["anomaly_label"] = iso.fit_predict(X)  # -1 for anomaly, 1 for normal
    df_features["anomaly_score"] = iso.decision_function(X)

    anomalies = df_features[df_features["anomaly_label"] == -1].copy()
    anomalies.sort_values(by="anomaly_score", ascending=True, inplace=True)

    print(f"Total nodes evaluated: {len(df_features)}")
    print(f"Anomalies detected: {len(anomalies)} ({len(anomalies)/len(df_features):.2%})")

    # Save flagged anomalies table
    anom_csv_path = os.path.join(RESULTS_DIR, "table3_structural_anomalies.csv")
    anomalies.to_csv(anom_csv_path, index=False)
    print("\nTop 10 Flagged Structural Anomalies:")
    print(anomalies.head(10)[["node_id", "degree", "clustering", "betweenness", "anomaly_score"]].to_string(index=False))

    # --- Plot: Structural Anomaly Visualization ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Panel A: Degree vs Clustering Coefficient
    normal = df_features[df_features["anomaly_label"] == 1]
    ax1.scatter(normal["degree"], normal["clustering"], c='#1f77b4', alpha=0.35, s=25, label='Normal Structure')
    ax1.scatter(anomalies["degree"], anomalies["clustering"], c='#d62728', alpha=0.9, s=55, edgecolors='black', linewidth=0.5, label='Structural Outlier')
    ax1.set_title("A. Degree vs. Clustering Coefficient", fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel("Degree (k)", fontsize=11)
    ax1.set_ylabel("Clustering Coefficient (C)", fontsize=11)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Annotate top extreme hubs/anomalies
    for _, row in anomalies.head(4).iterrows():
        ax1.annotate(f"Node {int(row['node_id'])}",
                     (row['degree'], row['clustering']),
                     textcoords="offset points", xytext=(8, -4),
                     fontsize=8.5, fontweight='bold', color='#900C3F')

    # Panel B: Betweenness Centrality vs. Degree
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
    fig4_path = os.path.join(RESULTS_DIR, "fig4_structural_anomalies.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"Saved: {fig4_path}")

    return df_features, betweenness


# ==========================================
# MODULE 4: Network Resilience Analysis
# ==========================================
def module_4_resilience_analysis(G, betweenness):
    print("\n" + "="*50)
    print("MODULE 4: Network Resilience Analysis")
    print("="*50)

    N0 = G.number_of_nodes()
    fractions = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    # Pre-rank nodes based on initial properties (fixed rankings as per requirements)
    degrees = dict(G.degree())
    degree_ranked_nodes = sorted(degrees, key=degrees.get, reverse=True)
    betweenness_ranked_nodes = sorted(betweenness, key=betweenness.get, reverse=True)

    results_resilience = []

    print(f"Analyzing network resilience across removal fractions: {fractions}")

    for f in fractions:
        num_remove = int(f * N0)

        # 1. Random Removal (10 independent runs)
        random_lcc_fractions = []
        for trial in range(10):
            rng = random.Random(42 + trial * 100)
            removed = set(rng.sample(list(G.nodes()), num_remove))
            G_temp = G.copy()
            G_temp.remove_nodes_from(removed)
            if G_temp.number_of_nodes() > 0 and len(G_temp) > 0:
                largest_cc = len(max(nx.connected_components(G_temp), key=len))
            else:
                largest_cc = 0
            random_lcc_fractions.append(largest_cc / N0)

        rand_mean = np.mean(random_lcc_fractions)
        rand_std = np.std(random_lcc_fractions)

        # 2. Targeted Degree Attack (Hub removal)
        removed_deg = set(degree_ranked_nodes[:num_remove])
        G_deg = G.copy()
        G_deg.remove_nodes_from(removed_deg)
        if G_deg.number_of_nodes() > 0:
            deg_lcc = len(max(nx.connected_components(G_deg), key=len)) / N0
        else:
            deg_lcc = 0.0

        # 3. Targeted Betweenness Attack (Bridge removal)
        removed_bet = set(betweenness_ranked_nodes[:num_remove])
        G_bet = G.copy()
        G_bet.remove_nodes_from(removed_bet)
        if G_bet.number_of_nodes() > 0:
            bet_lcc = len(max(nx.connected_components(G_bet), key=len)) / N0
        else:
            bet_lcc = 0.0

        results_resilience.append({
            "Fraction Removed (f)": f"{f:.2f}",
            "Nodes Removed": num_remove,
            "Random Removal (Mean LCC/N0)": round(rand_mean, 4),
            "Random Removal (Std Dev)": round(rand_std, 4),
            "Degree Attack (LCC/N0)": round(deg_lcc, 4),
            "Betweenness Attack (LCC/N0)": round(bet_lcc, 4)
        })

    df_resilience = pd.DataFrame(results_resilience)
    res_csv_path = os.path.join(RESULTS_DIR, "table4_resilience_analysis.csv")
    df_resilience.to_csv(res_csv_path, index=False)
    print(df_resilience.to_string(index=False))

    # --- Plot: Resilience Curves ---
    f_vals = [float(r["Fraction Removed (f)"]) * 100 for r in results_resilience]
    rand_means = [r["Random Removal (Mean LCC/N0)"] for r in results_resilience]
    rand_stds = [r["Random Removal (Std Dev)"] for r in results_resilience]
    deg_lccs = [r["Degree Attack (LCC/N0)"] for r in results_resilience]
    bet_lccs = [r["Betweenness Attack (LCC/N0)"] for r in results_resilience]

    plt.figure(figsize=(10, 6.5), dpi=300)
    plt.plot(f_vals, rand_means, 'o-', color='#2ca02c', linewidth=2.5, markersize=7, label='Random Node Failure (Avg 10 runs)')
    plt.fill_between(f_vals, np.array(rand_means) - np.array(rand_stds), np.array(rand_means) + np.array(rand_stds),
                     color='#2ca02c', alpha=0.18, label='Random Failure (±1 Std Dev)')
    plt.plot(f_vals, deg_lccs, 's--', color='#ff7f0e', linewidth=2.5, markersize=7, label='Targeted Degree Attack (Hub Removal)')
    plt.plot(f_vals, bet_lccs, '^-.', color='#d62728', linewidth=2.5, markersize=8, label='Targeted Betweenness Attack (Bridge Removal)')

    plt.axhline(0.5, color='#999999', linestyle=':', alpha=0.7, label='50% Connectivity Threshold')
    plt.title("Network Resilience: Relative Largest Connected Component vs. Node Removal", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Fraction of Nodes Removed (%)", fontsize=11)
    plt.ylabel("Relative LCC Size (|LCC| / N₀)", fontsize=11)
    plt.xticks(f_vals, [f"{int(v)}%" for v in f_vals], fontsize=10)
    plt.yticks(np.arange(0.0, 1.1, 0.1), [f"{v:.1f}" for v in np.arange(0.0, 1.1, 0.1)], fontsize=10)
    plt.ylim(-0.02, 1.05)
    plt.xlim(-0.5, 30.5)
    plt.legend(frameon=True, facecolor='white', framealpha=0.92, fontsize=10, loc='center right')
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig5_path = os.path.join(RESULTS_DIR, "fig5_network_resilience.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"Saved: {fig5_path}")

    return df_resilience, degree_ranked_nodes


# ==========================================
# MODULE 5: Information Diffusion Simulation
# ==========================================
def simulate_independent_cascade(graph, seed, p=0.03, rng=None):
    """
    Simulates information diffusion using the Independent Cascade (IC) model.
    - seed: starting active node
    - p: propagation probability
    Returns total activated nodes, step count, and progression history.
    """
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


def module_5_diffusion_simulation(G, degree_ranked_nodes):
    print("\n" + "="*50)
    print("MODULE 5: Information Diffusion Simulation (Independent Cascade)")
    print("="*50)

    N0 = G.number_of_nodes()
    p_cascade = 0.03
    n_simulations = 40  # >= 30 simulations per strategy

    # Scenario 1: Random Starting Node
    # Scenario 2: Top Hub (Highest-Degree Node in original network)
    top_hub = degree_ranked_nodes[0]
    print(f"Top Hub seed selected: Node {top_hub} (Degree = {G.degree(top_hub)})")

    # Scenario 3: Top Hub in Degraded Network (after 10% targeted degree removal)
    num_degrade = int(0.10 * N0)
    G_degraded = G.copy()
    G_degraded.remove_nodes_from(degree_ranked_nodes[:num_degrade])
    degraded_degrees = dict(G_degraded.degree())
    top_hub_degraded = max(degraded_degrees, key=degraded_degrees.get)
    print(f"Degraded Network Top Hub selected: Node {top_hub_degraded} (Degree = {G_degraded.degree(top_hub_degraded)})")

    scenarios = {
        "Random Starting Node": {"graph": G, "type": "random"},
        "Top Hub (Intact Network)": {"graph": G, "type": "hub", "seed": top_hub},
        "Top Hub (Degraded Network, 10% Removal)": {"graph": G_degraded, "type": "degraded_hub", "seed": top_hub_degraded}
    }

    diffusion_records = []
    sample_curves = {}

    for name, config in scenarios.items():
        spreads = []
        steps = []
        sample_histories = []

        print(f"Running {n_simulations} simulations for: {name}...")
        for i in range(n_simulations):
            rng = random.Random(1000 + i)
            if config["type"] == "random":
                seed_node = rng.choice(list(config["graph"].nodes()))
            else:
                seed_node = config["seed"]

            spread, n_steps, history = simulate_independent_cascade(config["graph"], seed_node, p=p_cascade, rng=rng)
            spreads.append(spread)
            steps.append(n_steps)
            if i < 5:
                sample_histories.append(history)

        mean_spread = np.mean(spreads)
        std_spread = np.std(spreads)
        mean_steps = np.mean(steps)
        frac_reached = (mean_spread / N0) * 100.0

        diffusion_records.append({
            "Scenario": name,
            "Target Graph Nodes": config["graph"].number_of_nodes(),
            "Seed Strategy": "Random Node" if config["type"] == "random" else f"Node {config['seed']}",
            "Simulations": n_simulations,
            "Mean Spread (Nodes)": round(mean_spread, 2),
            "Std Dev Spread": round(std_spread, 2),
            "Fraction of N0 Reached (%)": round(frac_reached, 2),
            "Mean Cascade Steps": round(mean_steps, 2)
        })
        sample_curves[name] = sample_histories

    df_diffusion = pd.DataFrame(diffusion_records)
    diff_csv_path = os.path.join(RESULTS_DIR, "table5_diffusion_simulation.csv")
    df_diffusion.to_csv(diff_csv_path, index=False)
    print("\n" + df_diffusion.to_string(index=False))

    # --- Plot: Diffusion Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Panel A: Bar Chart of Mean Fraction Reached
    labels = ["Random Node\n(Intact)", "Top Hub Node 107\n(Intact)", "Top Hub Node\n(Degraded Net 10%)"]
    means = df_diffusion["Fraction of N0 Reached (%)"].values
    stds = [(s / N0) * 100.0 for s in df_diffusion["Std Dev Spread"].values]
    colors = ['#1f77b4', '#2ca02c', '#d62728']

    bars = ax1.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor='black', linewidth=0.7)
    ax1.set_title("A. Average Information Reach (% of Original Network)", fontsize=13, fontweight='bold', pad=10)
    ax1.set_ylabel("Original Network Reached (%)", fontsize=11)
    ax1.set_ylim(0, max(means + stds) * 1.25)
    ax1.grid(True, linestyle='--', alpha=0.5, axis='y')

    # Add numeric labels on bars
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 0.8, f"{h:.1f}%",
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Panel B: Step-by-Step Cascade Growth
    for name, histories in sample_curves.items():
        # plot representative curve
        col = '#1f77b4' if 'Random' in name else ('#2ca02c' if 'Intact' in name else '#d62728')
        hist = max(histories, key=len)
        ax2.plot(range(len(hist)), hist, marker='o', linewidth=2, color=col, label=name)

    ax2.set_title("B. Independent Cascade Progression Over Steps", fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel("Diffusion Step (t)", fontsize=11)
    ax2.set_ylabel("Cumulative Active Nodes", fontsize=11)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig6_path = os.path.join(RESULTS_DIR, "fig6_information_diffusion.png")
    plt.savefig(fig6_path, dpi=300)
    plt.close()
    print(f"Saved: {fig6_path}")

    return df_diffusion


# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================
def main():
    print("="*60)
    print("STARTING FULL SNA MINI-PROJECT ANALYSIS PIPELINE")
    print("="*60)
    start_total = time.time()

    # Load
    G = load_dataset()

    # Module 1
    m1_stats = module_1_network_analysis(G)

    # Module 2
    df_comp = module_2_growth_models(G, m1_stats)

    # Module 3
    df_features, betweenness = module_3_anomaly_detection(G)

    # Module 4
    df_resilience, degree_ranked_nodes = module_4_resilience_analysis(G, betweenness)

    # Module 5
    df_diffusion = module_5_diffusion_simulation(G, degree_ranked_nodes)

    # Save summary metadata JSON for exact report integration
    summary_data = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": round(time.time() - start_total, 2),
        "module_1": {
            "nodes": m1_stats["n_nodes"],
            "edges": m1_stats["n_edges"],
            "avg_degree": round(m1_stats["avg_degree"], 4),
            "median_degree": float(m1_stats["median_degree"]),
            "max_degree": int(m1_stats["max_degree"]),
            "density": round(m1_stats["density"], 6),
            "avg_clustering": round(m1_stats["avg_clustering"], 4),
            "transitivity": round(m1_stats["transitivity"], 4)
        },
        "module_2": df_comp.to_dict(orient="records"),
        "module_3": {
            "total_nodes": len(df_features),
            "anomalies_detected": int((df_features["anomaly_label"] == -1).sum()),
            "top_anomalies": df_features[df_features["anomaly_label"] == -1].sort_values(by="anomaly_score").head(10).to_dict(orient="records")
        },
        "module_4": df_resilience.to_dict(orient="records"),
        "module_5": df_diffusion.to_dict(orient="records")
    }

    with open(os.path.join(RESULTS_DIR, "summary_metrics.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "="*60)
    print(f"ALL 5 MODULES COMPLETED SUCCESSFULLY in {time.time() - start_total:.2f}s!")
    print(f"Results and figures saved in '{RESULTS_DIR}/'")
    print("="*60)


if __name__ == "__main__":
    main()
