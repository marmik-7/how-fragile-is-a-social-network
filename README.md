# How Fragile Is a Social Network?
## A Study of Network Structure, Growth, Anomalies, and Resilience
**Undergraduate Social Network Analysis (SNA) Mini-Project**

---

## 📌 Project Overview
This project presents an empirical investigation into the structural characteristics, generative growth dynamics, structural anomalies, attack resilience, and information transmission properties of real-world human social connectivity using the **Stanford SNAP Facebook Combined Ego Networks** dataset ($N = 4,039$ nodes, $E = 88,234$ edges).

Designed specifically for an undergraduate Social Network Analysis course, the project avoids complex dashboards or heavyweight web applications in favor of rigorous Python analysis, academic visualizations, reproducible simulations, and a comprehensive research report.

---

## 👥 Four-Member Student Work Allocation

| Team Member | Assigned Responsibility | Primary Deliverables & Contributions |
| :--- | :--- | :--- |
| **Member 1** | **Module 1**: Dataset Curation, Network Statistics & Visualizations | Automated dataset download, NetworkX graph parsing, baseline topological metric calculations (degree, density, clustering, components), linear & log-log degree distributions, core backbone (k-core) and ego network visualizations. |
| **Member 2** | **Module 2**: Network Growth Model Comparison | Implementation and parameterization of Erdős–Rényi (random) and Barabási–Albert (preferential attachment) generative models, comparative topology analysis, log-log degree distribution overlays, and structural comparison charts. |
| **Member 3** | **Modules 3 & 4**: Structural Anomaly Detection & Network Resilience Experiments | Multidimensional feature extraction (degree, clustering, approx betweenness), Isolation Forest outlier classification, multi-strategy node removal experiments (random vs degree attack vs betweenness attack), and relative LCC percolation resilience curves. |
| **Member 4** | **Module 5**: Information Diffusion Simulation & Academic Compilation | Independent Cascade (IC) stochastic diffusion engine, multi-scenario cascade benchmarking (random seed vs top hub vs degraded network hub), cross-module pipeline integration, and academic report compilation. |

*Note: All four members contributed to analyzing the empirical findings and preparing for the viva voce presentation.*

---

## 🔬 Five Core Modules

1. **Module 1: Network Analysis and Visualization**
   - Verified real-world SNAP Facebook graph statistics: 4,039 nodes, 88,234 edges, average degree $\langle k \rangle = 43.69$, clustering coefficient $C = 0.6055$, density $D = 0.01082$.
   - Produced high-resolution linear and log-log degree distributions highlighting scale-free right-skewness.
   - Generated readable 2-panel visualizations of the 35-core network backbone and primary hub (Node 107) ego network.

2. **Module 2: Network Growth Model Comparison**
   - Synthesized comparable Erdős–Rényi ($p = 0.01082$) and Barabási–Albert ($m = 22$) graphs matching node count and average degree.
   - Proved that the ER model fails entirely ($k_{\max} = 67$, $C = 0.0108$), while the BA model generates heavy-tail hubs ($k_{\max} = 522$) but lacks social triadic closure ($C = 0.0382$).
   - Concluded that real social graphs require both preferential attachment and community homophily.

3. **Module 3: Structural Anomaly Detection**
   - Formulated 3D feature representation: $\mathbf{x}_i = [k_i, C_i, B_i]^T$ with approximate betweenness centrality ($k = 150$ pivots).
   - Applied scikit-learn's `IsolationForest` ($\alpha = 0.015$) to isolate 61 structural outliers.
   - Identified key archetypes: super-hubs (Node 107, betweenness $\approx 0.498$), community gateways, and low-degree bridges (Node 860: degree 2, betweenness $0.0505$).
   - Explicitly clarified that flagged nodes are topological outliers, not malicious accounts or bots.

4. **Module 4: Network Resilience Analysis (Main Experiment)**
   - Stress-tested graph fragmentation under node removals from 0% to 30% in 5% increments.
   - Compared: Random Node Failure (averaged across 10 trials), Targeted Degree Attack (hub removal), and Targeted Betweenness Attack (bridge removal).
   - Discovered that the network is highly robust to random failures (retains 66.36% connectivity at 30% removal), but catastrophically fragile to betweenness attacks: **removing merely 5% of bridge nodes shatters the largest component to 29.96%**.

5. **Module 5: Information Diffusion Simulation**
   - Implemented the Independent Cascade model ($p = 0.03$, 40 simulation runs per condition).
   - Showed that the intact top hub reaches **27.01%** of the network in 19.2 steps, while a random seed reaches **9.98%**.
   - Proved that structural damage cripples diffusion: the top hub in a degraded network (after 10% hub removal) reaches only **0.54%** of the population, demonstrating the severe operational consequences of network fragmentation.

---

## 📂 Repository Structure

```
SNA Project/
├── data/
│   └── facebook_combined.txt.gz      # Stanford SNAP dataset (downloaded automatically)
├── results/
│   ├── fig1_network_visualization.png # Core backbone and ego network plots
│   ├── fig2_degree_distribution.png   # Linear and log-log degree distributions
│   ├── fig3_model_comparison.png      # Real vs ER vs BA comparative plots
│   ├── fig4_structural_anomalies.png  # Isolation Forest anomaly scatter plots
│   ├── fig5_network_resilience.png    # Relative LCC resilience curves
│   ├── fig6_information_diffusion.png # Independent Cascade reach bar chart & steps
│   ├── table1_network_summary.csv     # Baseline network summary statistics
│   ├── table2_model_comparison.csv    # Comparative model metrics
│   ├── table3_structural_anomalies.csv# All 61 flagged outlier nodes
│   ├── table4_resilience_analysis.csv # Node removal percolation data
│   ├── table5_diffusion_simulation.csv# Information diffusion reach and duration
│   └── summary_metrics.json          # Machine-readable comprehensive metrics log
├── Network_Resilience_Analysis.ipynb  # Complete executable Jupyter Notebook
├── project_report.md                  # Comprehensive academic mini-project report
├── requirements.txt                   # Required Python libraries
├── run_analysis.py                    # Standalone end-to-end Python script
├── build_notebook.py                  # Script used to generate the notebook
└── README.md                          # Project documentation and instructions
```

---

## ⚙️ Installation and Execution Guide

### Prerequisites
* Python 3.9+ (tested on Python 3.12)
* Jupyter Notebook or JupyterLab (or Google Colab)

### Step 1: Clone or Open the Workspace
```bash
git clone <repository-url>
cd "SNA Project"
```

### Step 2: Install Dependencies
Install all required libraries using `pip`:
```bash
pip install -r requirements.txt
```

*Required packages:*
- `networkx>=3.0`
- `pandas>=2.0.0`
- `numpy>=1.24.0`
- `matplotlib>=3.7.0`
- `scikit-learn>=1.2.0`
- `scipy>=1.10.0`

### Step 3: Run the Analysis

#### Option A: Running the Jupyter Notebook (Recommended for Viva / Evaluation)
Launch Jupyter Notebook:
```bash
jupyter notebook Network_Resilience_Analysis.ipynb
```
Select **Kernel -> Restart & Run All**. The notebook runs from top to bottom, automatically downloads the SNAP dataset, computes all metrics, displays interactive pandas tables, and renders all figures inline.

#### Option B: Running in Google Colab
1. Upload `Network_Resilience_Analysis.ipynb` to [Google Colab](https://colab.research.google.com).
2. The notebook automatically downloads the SNAP dataset into Colab's local runtime storage.
3. Select **Runtime -> Run all**.

#### Option C: Running the Standalone Python Pipeline
To regenerate all figures and CSV tables directly in the command line:
```bash
python run_analysis.py
```
Total execution time is approximately **70–85 seconds**.

---

## 📊 Summary of Actual Results

| Module | Core Question | Real Facebook Metric | Baseline Comparison |
| :--- | :--- | :--- | :--- |
| **Module 1** | Scale and Clustering | $N = 4,039$, $E = 88,234$ | $\langle k \rangle = 43.69$, $C = 0.6055$, $T = 0.5192$ |
| **Module 2** | Generative Models | Real $k_{\max} = 1,045$, $C = 0.6055$ | ER ($k_{\max} = 67, C = 0.0108$); BA ($k_{\max} = 522, C = 0.0382$) |
| **Module 3** | Structural Outliers | 61 outliers identified (1.51%) | Node 107 betweenness $\approx 0.498$; Node 860 bridge degree = 2 |
| **Module 4** | 5% Node Removal ($f=0.05$) | Random Failure: **94.33%** LCC | Degree Attack: **92.82%**; Betweenness Attack: **29.96%** |
| **Module 4** | 30% Node Removal ($f=0.30$) | Random Failure: **66.36%** LCC | Degree Attack: **40.08%**; Betweenness Attack: **13.47%** |
| **Module 5** | Diffusion Reach ($p=0.03$) | Intact Hub: **27.01%** (1,091 nodes) | Random Seed: **9.98%**; Degraded Hub: **0.54%** (21.8 nodes) |

---

## 📜 Academic References
1. J. McAuley and J. Leskovec. *Learning to Discover Social Circles in Ego Networks*. In NeurIPS, 2012. SNAP Dataset: [https://snap.stanford.edu/data/egonets-Facebook.html](https://snap.stanford.edu/data/egonets-Facebook.html).
2. A.-L. Barabási and R. Albert. *Emergence of scaling in random networks*. Science, 286(5439):509–512, 1999.
3. P. Erdős and A. Rényi. *On the evolution of random graphs*. Publ. Math. Inst. Hung. Acad. Sci., 5:17–61, 1960.
4. R. Albert, H. Jeong, and A.-L. Barabási. *Error and attack tolerance of complex networks*. Nature, 406(6794):378–382, 2000.
5. D. Kempe, J. Kleinberg, and É. Tardos. *Maximizing the spread of influence through a social network*. In ACM KDD, 2003.
6. F. T. Liu, K. M. Ting, and Z.-H. Zhou. *Isolation Forest*. In IEEE ICDM, 2008.
