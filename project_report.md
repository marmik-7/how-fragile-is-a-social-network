# How Fragile Is a Social Network?
## A Study of Network Structure, Growth, Anomalies, and Resilience

**An Undergraduate Social Network Analysis (SNA) Mini-Project Report**

---

### Project Metadata & Student Team Information

| Detail | Specification |
| :--- | :--- |
| **Project Title** | How Fragile Is a Social Network? A Study of Network Structure, Growth, Anomalies, and Resilience |
| **Course** | Social Network Analysis (SNA) |
| **Academic Year** | 2025–2026 |
| **Department** | Department of Computer Science and Engineering |
| **Institution** | [College / University Name Placeholder] |
| **Faculty Guide / Supervisor** | Prof. [Faculty Guide Name Placeholder], [Designation] |

#### Group Members and Work Allocation

| Student Name | Roll Number / USN | Core Module Responsibility | Specific Contributions |
| :--- | :--- | :--- | :--- |
| **[Student 1 Name]** | [Roll No 1] | **Module 1**: Dataset & Topology | Dataset acquisition, pipeline setup, global & local metric computation, degree distribution, and network structural layout visualization. |
| **[Student 2 Name]** | [Roll No 2] | **Module 2**: Network Growth Models | Implementation of Erdős–Rényi and Barabási–Albert preferential attachment models, comparative topology, and growth mechanism analysis. |
| **[Student 3 Name]** | [Roll No 3] | **Modules 3 & 4**: Anomalies & Resilience | Multi-feature extraction, unsupervised Isolation Forest anomaly detection, progressive node removal experiments, and relative LCC resilience curves. |
| **[Student 4 Name]** | [Roll No 4] | **Module 5**: Diffusion & Report | Independent Cascade simulation across intact/degraded graphs, seed-selection benchmarking, cross-module synthesis, and report compilation. |

---

## Abstract

Social network structures dictate both information transmission capacity and systemic vulnerability to node loss. This project investigates the structural topology, growth dynamics, anomalous nodes, failure resilience, and information transmission properties of real-world human social connectivity using the Stanford Network Analysis Platform (SNAP) Facebook Combined Ego Networks dataset ($N = 4,039$, $E = 88,234$). 

First, structural analysis reveals that the network possesses a heavy-tailed degree distribution ($k_{\max} = 1,045$) coupled with high local clustering ($C = 0.6055$), displaying a hub-dominated structure with strong triadic closure. Second, comparative evaluation against synthetic models demonstrates that while the Erdős–Rényi random model fails completely ($C = 0.0108$, $k_{\max} = 67$), the Barabási–Albert preferential attachment baseline reproduces hub emergence ($k_{\max} = 522$) but underestimates triadic closure ($C = 0.0382$), demonstrating that human sociality combines preferential attachment with community homophily. Third, structural anomaly detection via an unsupervised Isolation Forest implementation identifies 61 structural outliers (1.51%), highlighting central hubs and inter-community articulation bridges. Fourth, resilience testing under progressive node removal (0% to 30% in 5% increments) reveals extreme robustness to random node loss (retaining 66.36% connectivity at 30% removal) but pronounced fragility to targeted bridge removal, where removing merely 5% of high-betweenness nodes reduces the largest connected component to 29.96%. Finally, Independent Cascade simulations ($p = 0.03$, 40 runs per scenario) demonstrate that initiating diffusion from a central hub reaches 27.01% of the network, whereas topological degradation from a 10% hub removal curtails diffusion reach to just 0.54%. These findings illustrate how structural bottlenecks govern connectivity and cascade dynamics in social networks.

---

## 1. Introduction

Complex networks serve as the foundational representation for interconnected systems across biological, technological, and social domains. In online social networks, vertices represent individuals and edges represent friendship ties or communication channels. Understanding the topology of these graphs is central to Social Network Analysis (SNA), as structural properties govern how information spreads, how groups organize, and how networks respond to node removal or structural attrition.

Social networks possess distinct topological characteristics that differentiate them from classical random graphs:
1. **Heavy-Tailed Degree Distributions**: The majority of individuals maintain modest social circles, while a small group of central hubs possesses hundreds or thousands of connections.
2. **High Clustering (Triadic Closure)**: A high probability that two neighbors of a given individual are themselves connected ("friends of friends become friends").
3. **Short Average Path Lengths**: Any two individuals can typically connect across very few intermediate edges.

This project delivers a multi-faceted investigation into the stability, growth models, structural outliers, and information cascade dynamics of the Stanford SNAP Facebook Combined Ego dataset, addressing the core question: **How fragile is a social network, and how do structural bottlenecks govern its resilience?**

---

## 2. Problem Statement

Real-world communication platforms and social networks frequently experience operational disruptions, such as user deactivations, account suspensions, or systematic loss of key individuals. While theoretical models indicate that hub-dominated networks resist random node loss, real social graphs feature dense community clusters connected by sparse bridges.

The core problems addressed in this investigation are:
1. **Topological Characterization**: What are the baseline macro and micro structural properties of real-world Facebook friendship graphs?
2. **Generative Model Fidelity**: How do classical graph models (Erdős–Rényi random graphs and Barabási–Albert preferential attachment) compare against real-world social topology?
3. **Structural Outlier Isolation**: How can unsupervised methods detect structural anomalies (bridges and central hubs) using node-level connectivity features?
4. **Resilience to Node Removal**: To what extent does the network maintain global connectivity under random node removal versus targeted removal of hubs (degree-based) versus bridges (betweenness-based)?
5. **Impact on Dynamic Information Diffusion**: How does structural node loss impair the ability of information to cascade across the network?

---

## 3. Project Objectives

The project executes five structured modules aligned with the Social Network Analysis curriculum:
1. **Module 1: Network Analysis & Visualization**: Load the Stanford SNAP Facebook network, calculate baseline topological metrics (nodes, edges, average degree, density, clustering, transitivity, components), and generate clean visualizations of degree distributions, network structure, and clustering.
2. **Module 2: Network Growth Model Comparison**: Generate synthetic Erdős–Rényi and Barabási–Albert graphs matching the node count and average degree of the Facebook dataset, systematically comparing their degree distributions, transitivity, and assortativity.
3. **Module 3: Structural Anomaly Detection**: Represent nodes using degree, clustering coefficient, and approximate betweenness centrality, applying an unsupervised Isolation Forest implementation to identify topological outliers.
4. **Module 4: Network Resilience Analysis**: Quantitatively evaluate network connectivity by measuring the relative size of the Largest Connected Component ($|LCC|/N_0$) across random node removal (10 runs), targeted hub removal (degree-based), and targeted bridge removal (betweenness-based) from 0% to 30% node removal.
5. **Module 5: Information Diffusion Simulation**: Implement the Independent Cascade (IC) model ($p = 0.03$, 40 trials per strategy) comparing cascade reach from a random seed, a central hub, and a central hub in a degraded network.

---

## 4. Dataset Description

The empirical evaluation utilizes the **Facebook Combined Ego Networks** dataset provided by the Stanford Network Analysis Platform (SNAP).

* **Official Dataset Page**: [https://snap.stanford.edu/data/egonets-Facebook.html](https://snap.stanford.edu/data/egonets-Facebook.html)
* **Direct Archive Download**: [https://snap.stanford.edu/data/facebook_combined.txt.gz](https://snap.stanford.edu/data/facebook_combined.txt.gz)
* **Data Nature**: Undirected, unweighted static graph of verified mutual Facebook friendships collected through survey participants.
* **Component Structure**: The dataset contains 4,039 nodes and 88,234 edges, representing an interconnected friendship network formed from 10 surveyed circles.
* **Important Clarification**: The dataset contains exclusively structural topology (friendship links). It does not contain temporal interaction histories, posts, or messages. Consequently, dynamic processes such as information diffusion are modeled through computational simulation.

---

## 5. Methodology and Mathematical Formulations

### 5.1 Topological Metrics (Module 1)
Let the social network be modeled as an undirected, unweighted graph $G = (V, E)$, where $V$ is the set of vertices ($|V| = N$) and $E$ is the set of edges ($|E| = E$).

1. **Degree ($k_i$) and Average Degree ($\langle k \rangle$)**:
   $$\langle k \rangle = \frac{1}{N} \sum_{i \in V} k_i = \frac{2E}{N}$$

2. **Network Density ($D$)**:
   The ratio of existing edges to all possible edges:
   $$D = \frac{2E}{N(N - 1)}$$

3. **Local Clustering Coefficient ($C_i$)**:
   Measures the fraction of pairs of neighbors of node $i$ that are connected (triadic closure):
   $$C_i = \frac{2 e_i}{k_i(k_i - 1)}$$
   where $e_i$ is the number of edges between neighbors of $i$. The average clustering is:
   $$C = \frac{1}{N} \sum_{i=1}^N C_i$$

4. **Global Transitivity ($T$)**:
   Defined as the fraction of transitive triplets across the entire network:
   $$T = \frac{3 \times \text{Number of Triangles in } G}{\text{Number of Connected Triples of Vertices}}$$

5. **Connected Components and Relative LCC Size**:
   A connected component is a maximal connected subgraph. The largest connected component is denoted $LCC$. The relative LCC fraction is:
   $$S = \frac{|LCC|}{N_0}$$

### 5.2 Network Growth Models (Module 2)

1. **Erdős–Rényi (ER) Random Graph Model $G(N, p)$**:
   Each of the $\binom{N}{2}$ possible edges is included independently with probability:
   $$p = \frac{2E}{N(N-1)}$$
   The degree distribution is Poisson/Binomial:
   $$P(k) = e^{-\langle k \rangle} \frac{\langle k \rangle^k}{k!}$$
   Expected clustering equals the edge probability: $\mathbb{E}[C_{ER}] = p$.

2. **Barabási–Albert (BA) Preferential Attachment Model**:
   Serves as a preferential attachment baseline. Starting with an initial seed graph, each new node attaches to $m \approx \langle k \rangle / 2$ existing nodes with probability proportional to their current degree:
   $$\Pi(i) = \frac{k_i}{\sum_{j \in V} k_j}$$
   This mechanism generates a heavy-tailed degree distribution with hubs.

### 5.3 Structural Anomaly Detection via Isolation Forest (Module 3)
To detect topologically unusual nodes without assuming a parametric distribution, each node $i$ is represented as a 3D structural feature vector:
$$\mathbf{x}_i = \left[ k_i, \, C_i, \, B_i \right]^T \in \mathbb{R}^3$$
where:
* $k_i$ is degree (local connectivity).
* $C_i$ is local clustering coefficient (neighborhood cohesion).
* $B_i$ is betweenness centrality (brokerage role across the global graph):
  $$B_i = \sum_{s \neq i \neq t} \frac{\sigma_{st}(i)}{\sigma_{st}}$$
  Approximated using $k = 150$ pivot vertices for computational efficiency.

**Isolation Forest Method**:
Isolation Forest is employed as an unsupervised method to isolate structural outliers in this 3D feature space. Outlier instances $\mathbf{x}$ inhabit sparse regions and are isolated with fewer random partitions. We set contamination $\alpha = 0.015$ (top 1.5% structural outliers).

> **Clarification**: Detected nodes are purely structural outliers (such as major hubs and inter-community bridges), not malicious users or bots.

### 5.4 Network Resilience Analysis (Module 4)
We evaluate network connectivity under progressive node removals $f \in \{0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$:
1. **Random Node Removal**: A uniform random subset of size $n_f = \lfloor f \cdot N_0 \rfloor$ is removed. We execute 10 independent trials and compute sample mean $\mu_{rand}(f)$ and standard deviation $\sigma_{rand}(f)$.
2. **Targeted Hub Removal (Degree-based)**: Nodes are removed in descending order of initial degree $k_i$.
3. **Targeted Bridge Removal (Betweenness-based)**: Nodes are removed in descending order of initial betweenness $B_i$.

The response variable is the relative size of the largest connected component:
$$S(f) = \frac{|LCC(f)|}{N_0}$$

### 5.5 Information Diffusion: Independent Cascade Model (Module 5)
The Independent Cascade (IC) model (Kempe et al., 2003) simulates stochastic transmission:
* **State Space**: Each node $v \in V$ is either *Inactive* or *Active*.
* **Initial State**: At time $t = 0$, a seed node $s$ is activated.
* **Propagation**: At step $t \ge 1$, each newly activated node $u$ has a single chance to activate each inactive neighbor $v$ with probability $p = 0.03$.
* **Termination**: The process terminates when no new nodes are activated.

We execute 40 independent simulations across three experimental conditions:
* Condition 1: Random seed node in the intact network.
* Condition 2: Central hub (Node 107) in the intact network.
* Condition 3: Central hub in the degraded network (after 10% targeted hub removal).

---

## 6. Implementation Architecture

The project is structured for clean modular execution:

```
SNA Project/
├── data/
│   └── facebook_combined.txt.gz      <- Stanford SNAP dataset (auto-downloaded)
├── results/
│   ├── fig1_network_visualization.png <- Network structure layout & clustering distribution
│   ├── fig2_degree_distribution.png   <- Linear histogram & log-log degree distribution
│   ├── fig3_model_comparison.png      <- Real vs ER vs BA comparative plots
│   ├── fig4_structural_anomalies.png  <- Isolation Forest outlier scatter plots
│   ├── fig5_network_resilience.png    <- Resilience curves (Random vs Hub vs Bridge removal)
│   ├── fig6_information_diffusion.png <- Cascade reach bar chart & step progression
│   ├── table1_network_summary.csv     <- Baseline topological metrics
│   ├── table2_model_comparison.csv    <- Real vs ER vs BA comparison metrics
│   ├── table3_structural_anomalies.csv<- All 61 flagged outlier nodes & features
│   ├── table4_resilience_analysis.csv <- Node removal resilience data table
│   ├── table5_diffusion_simulation.csv<- IC diffusion simulation reach & duration
│   └── summary_metrics.json          <- Machine-readable raw metrics log
├── run_analysis.py                    <- Standalone Python execution pipeline
├── build_notebook.py                  <- Programmatic Jupyter notebook constructor
├── Network_Resilience_Analysis.ipynb  <- Executed notebook with embedded figures
├── requirements.txt                   <- Environment specifications
├── README.md                          <- Setup and execution guide
└── project_report.md                  <- This comprehensive academic report
```

---

## 7. Experimental Results and Analysis

All reported values reflect the actual computational outputs generated by the analysis pipeline.

### 7.1 Module 1: Baseline Network Topology

#### Table 1: Summary Statistics of the Facebook Combined Network
*(Generated and saved in `results/table1_network_summary.csv`)*

| Metric Name | Notation / Formula | Empirical Value |
| :--- | :--- | :--- |
| **Total Nodes** | $N$ | **4,039** |
| **Total Edges** | $E$ | **88,234** |
| **Average Degree** | $\langle k \rangle = 2E/N$ | **43.6910** |
| **Median Degree** | $\text{Median}(k)$ | **25.0** |
| **Minimum Degree** | $k_{\min}$ | **1** |
| **Maximum Degree (Top Hub)** | $k_{\max}$ | **1,045** (Node 107) |
| **Network Density** | $D = \frac{2E}{N(N-1)}$ | **0.010820** |
| **Average Clustering Coefficient** | $C = \frac{1}{N}\sum C_i$ | **0.6055** |
| **Global Transitivity** | $T$ | **0.5192** |
| **Connected Components** | $N_{CC}$ | **1** |
| **Largest Connected Component Size** | $|LCC|$ | **4,039** (100.0%) |

![Figure 2: Degree Distribution](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig2_degree_distribution.png)
*Figure 2: Degree distribution of the Facebook network. (Left) Linear scale histogram showing strong right-skewness with mean degree 43.7 and median degree 25.0. (Right) Log-log plot illustrating heavy-tailed scaling characteristic of hub-dominated networks.*

![Figure 1: Network Visualization](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig1_network_visualization.png)
*Figure 1: Network structure layout and clustering distribution. (Left) Structural layout showing dense interconnected core connectivity, with nodes sized by degree and colored by clustering coefficient. (Right) Local clustering coefficient distribution across all 4,039 nodes, illustrating high triadic closure with mean $C = 0.6055$.*

### 7.2 Module 2: Network Growth Model Comparison
We generated an Erdős–Rényi graph $G(N=4039, p=0.010820)$ and a Barabási–Albert preferential attachment graph $BA(N=4039, m=22)$ to compare against the real Facebook network.

#### Table 2: Comparative Structural Metrics Across Network Models
*(Generated and saved in `results/table2_model_comparison.csv`)*

| Network Model | Nodes ($N$) | Edges ($E$) | Avg Degree ($\langle k \rangle$) | Max Degree ($k_{\max}$) | Density ($D$) | Clustering ($C$) | Transitivity ($T$) | Assortativity ($r$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Facebook** | **4,039** | **88,234** | **43.69** | **1,045** | **0.010820** | **0.6055** | **0.5192** | **+0.0636** |
| **Erdős–Rényi (Random)** | 4,039 | 87,553 | 43.35 | 67 | 0.010736 | 0.0108 | 0.0108 | +0.0031 |
| **Barabási–Albert (Preferential Attachment)** | 4,039 | 88,374 | 43.76 | 522 | 0.010837 | 0.0382 | 0.0366 | -0.0111 |

![Figure 3: Growth Model Comparison](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig3_model_comparison.png)
*Figure 3: Synthetic vs. empirical network comparison. (Left) Log-log degree distribution overlay showing that ER has an exponential drop-off, BA displays heavy-tailed preferential attachment scaling, and Real Facebook displays a hub-dominated distribution. (Right) Clustered bar chart highlighting the substantial difference in clustering coefficient ($C = 0.6055$ vs $0.0108$ and $0.0382$).*

#### Model Comparison Insights:
1. **The ER Failure**: The ER model matches overall density, but its Poisson degree distribution prevents the emergence of central hubs ($k_{\max} = 67$ vs real $1,045$). Furthermore, its clustering coefficient ($C = 0.0108$) is 56 times lower than the real network.
2. **The BA Preferential Attachment Baseline**: The BA model reproduces the emergence of dominant hubs ($k_{\max} = 522$) through preferential attachment. However, it generates low triadic closure ($C = 0.0382$).
3. **The Social Network Signature**: Real human networks are characterized by **triadic closure and homophily**: "friends of friends become friends." Preferential attachment explains hub emergence, but high clustering reflects community organization.

### 7.3 Module 3: Structural Anomaly Detection
Isolation Forest was fitted onto the standardized 3D feature matrix $[k_i, C_i, B_i]$. At a contamination threshold of $\alpha = 0.015$, exactly 61 nodes were identified as structural outliers.

#### Table 3: Top 10 Flagged Structural Anomalies and Feature Profiles
*(Generated and saved in `results/table3_structural_anomalies.csv`)*

| Node ID | Degree ($k$) | Clustering Coeff ($C$) | Approx Betweenness ($B$) | Isolation Score | Structural Archetype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **107** | 1,045 | 0.0490 | 0.49807 | -0.2101 | **Dominant Central Hub**: High degree, controls ~50% of shortest paths |
| **1684** | 792 | 0.0448 | 0.35758 | -0.2056 | **Major Hub**: High brokerage, low clustering |
| **1912** | 755 | 0.1055 | 0.22958 | -0.2033 | **Major Hub**: Broad connectivity across multiple groups |
| **3437** | 547 | 0.0322 | 0.20560 | -0.2028 | **Major Hub**: Community gateway |
| **0** | 347 | 0.0420 | 0.15332 | -0.1960 | **Central Hub**: High inter-group connectivity |
| **348** | 229 | 0.1230 | 0.03411 | -0.1636 | **Secondary Hub**: Dense intra-cluster connectivity |
| **860** | 2 | 0.0000 | 0.05046 | -0.1597 | **Critical Bridge**: Degree of only 2, but vital topological bottleneck |
| **698** | 68 | 0.1313 | 0.09327 | -0.1584 | **Intermediate Hub**: Moderate bridge |
| **1085** | 66 | 0.2438 | 0.14087 | -0.1461 | **High-Brokerage Connector**: High betweenness despite moderate degree |
| **563** | 91 | 0.1849 | 0.05324 | -0.1452 | **Cluster Broker**: Links sub-communities |

![Figure 4: Structural Anomalies](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig4_structural_anomalies.png)
*Figure 4: Unsupervised structural anomaly detection via Isolation Forest. (Left) Degree vs. Clustering Coefficient highlighting the distinct separation of major hubs (high $k$, low $C$). (Right) Betweenness Centrality vs. Degree revealing high-brokerage bridge nodes (such as Node 860 and Node 1085) with elevated betweenness relative to degree.*

#### Interpretation of Structural Outliers:
* **Central Hubs**: Nodes 107, 1684, and 1912 exhibit very high connectivity ($k > 700$) and lower clustering because their neighbors belong to distinct sub-communities.
* **Structural Bottlenecks**: Node 860 has a degree of only 2, yet exhibits a betweenness of $0.0505$. It sits on the shortest paths connecting two subgraphs.
* *Note*: These nodes reflect topological uniqueness, not malicious accounts or bots.

### 7.4 Module 4: Network Resilience Analysis (The Main Experiment)
We tested network breakdown under random node removal versus targeted removal strategies.

#### Table 4: Network Resilience and Largest Component Fraction ($|LCC|/N_0$)
*(Generated and saved in `results/table4_resilience_analysis.csv`)*

| Fraction Removed ($f$) | Nodes Removed | Random Node Removal (Mean LCC $\pm$ Std) | Targeted Hub Removal (LCC) | Targeted Bridge Removal (LCC) |
| :--- | :--- | :--- | :--- | :--- |
| **0.00 (0%)** | 0 | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 |
| **0.05 (5%)** | 201 | 0.9433 $\pm$ 0.0135 | 0.9282 | **0.2996** |
| **0.10 (10%)** | 403 | 0.8885 $\pm$ 0.0160 | 0.8779 | **0.2154** |
| **0.15 (15%)** | 605 | 0.8322 $\pm$ 0.0201 | 0.7017 | **0.1956** |
| **0.20 (20%)** | 807 | 0.7774 $\pm$ 0.0227 | 0.6581 | **0.1760** |
| **0.25 (25%)** | 1,009 | 0.7262 $\pm$ 0.0205 | 0.4382 | **0.1552** |
| **0.30 (30%)** | 1,211 | 0.6636 $\pm$ 0.0433 | 0.4008 | **0.1347** |

![Figure 5: Network Resilience Curves](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig5_network_resilience.png)
*Figure 5: Network resilience under node removal. Random node removal exhibits smooth linear degradation, maintaining over 66% connectivity at 30% removal. Targeted hub removal causes substantial erosion after 15% removal. Targeted bridge removal causes rapid collapse at merely 5% node removal, shrinking the LCC from 100% to under 30%.*

#### Resilience Findings:
1. **Random Node Removal Robustness**: The network exhibits high tolerance to random node loss. Because the degree distribution is right-skewed, a randomly selected node is almost certainly a peripheral node. Removing 1,211 random nodes (30%) leaves the largest component with 2,680 interconnected nodes (66.36%).
2. **Targeted Hub Removal Dynamics**: Systematically removing central hubs hollows out dense cores. The LCC remains relatively connected up to 10% removal ($S = 0.8779$), before declining at 15% ($S = 0.7017$) and 30% ($S = 0.4008$).
3. **Fragility to Targeted Bridge Removal**: Removing just 5% of the highest-betweenness nodes drops the largest connected component to **29.96%**, and 10% drops it to **21.54%**.
   - *Why is bridge removal more impactful than hub removal?*
   High-degree hubs are predominantly local to their dense community clusters. In contrast, nodes with high betweenness centrality serve as **inter-community bridges**. Removing these bridge nodes disconnects the global pathways between clusters, fragmenting the network into isolated subgraphs.

### 7.5 Module 5: Information Diffusion Simulation
Using the Independent Cascade model ($p = 0.03$), we executed 40 Monte Carlo runs per scenario.

#### Table 5: Independent Cascade Diffusion Simulation Results ($p = 0.03$, 40 Runs)
*(Generated and saved in `results/table5_diffusion_simulation.csv`)*

| Scenario | Target Network | Seed Node | Mean Spread (Nodes) | Spread Std Dev | Fraction of $N_0$ Reached (%) | Mean Duration (Steps) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Starting Node** | Intact ($N=4,039$) | Uniform Random | 403.28 | 523.82 | **9.98%** | 11.55 |
| **Top Hub (Node 107)** | Intact ($N=4,039$) | Node 107 ($k=1,045$) | **1,091.03** | 278.05 | **27.01%** | 19.20 |
| **Top Hub in Degraded Net** | Degraded ($N=3,636$) | Node 3830 ($k=107$) | **21.80** | 17.74 | **0.54%** | 7.52 |

![Figure 6: Information Diffusion Simulation](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig6_information_diffusion.png)
*Figure 6: Information diffusion dynamics under the Independent Cascade model. (Left) Mean network reach (%) comparing Random Seed (9.98%), Top Hub (27.01%), and Degraded Network Hub (0.54%). (Right) Cumulative cascade progression over discrete time steps.*

#### Diffusion Insights:
1. **Diffusion from Structurally Important Nodes**: Initiating a cascade from Node 107 reaches on average 1,091 individuals (27.01% of the entire network) in 19.2 steps. With degree $k = 1,045$, the expected first-step activations alone equal $1,045 \times 0.03 \approx 31.4$ neighbors, quickly reaching multiple surrounding circles.
2. **High Variance of Random Seeds**: A random seed achieves an average reach of 9.98%, but exhibits large variance ($\sigma = 523.82$). When a low-degree peripheral node is selected, the cascade dies within 1–3 steps; when a well-connected node is selected by chance, the cascade propagates further.
3. **Impact of Structural Damage on Diffusion**: In the 10% degraded network, seeding the most connected remaining node (Node 3830) yields an average reach of only 21.8 nodes (0.54%). 
   - *Conclusion*: Network connectivity directly governs dynamic cascade processes. Topological fragmentation confines spreading to small local components.

---

## 8. Discussion

### 8.1 The Structural Duality of Social Networks
Our empirical findings illustrate a key structural duality:
* The network is robust against random node loss: the majority of nodes are peripheral from the perspective of global connectivity.
* However, connectivity is highly concentrated: Node 107 participates in nearly 50% of all shortest paths, and removing the top 5% of betweenness bridge nodes fragments the graph into isolated components.

### 8.2 Real-World Context
In real-world networks (such as communication networks or collaborative platforms), understanding this fragility has practical value:
1. **Information Transmission**: Disseminating critical announcements or understanding viral trends requires identifying central connectors.
2. **Network Robustness**: Maintaining alternative cross-cluster links prevents communication breakdown when key liaison individuals leave an organization.

---

## 9. Limitations

1. **Static Graph Assumption**: The dataset represents a static snapshot. In practice, social ties evolve over time.
2. **Fixed Centrality Rankings in Resilience Analysis**: Node removal rankings were computed once on the initial graph to keep computation tractable.
3. **Simulated Diffusion Process**: The Independent Cascade model is a stochastic simulation benchmark; real human sharing behavior also depends on individual interest, content relevance, and social context.

---

## 10. Conclusion and Future Scope

### 10.1 Conclusion
This undergraduate mini-project conducted a five-module investigation of the Facebook Combined Ego Networks dataset:
1. Verified baseline structural metrics, observing a hub-dominated degree distribution ($k_{\max} = 1,045$) and high clustering ($C = 0.6055$).
2. Demonstrated that while the Erdős–Rényi model fails to capture hubs or clustering, the Barabási–Albert model demonstrates hub emergence via preferential attachment but underestimates triadic closure.
3. Implemented an unsupervised Isolation Forest method to identify 61 structural outliers based on degree, clustering, and betweenness centrality.
4. Experimentally demonstrated that the network is resilient to random node loss (66.36% connectivity at 30% removal) but highly sensitive to targeted bridge removal (collapsing to 29.96% connectivity at 5% removal).
5. Illustrated that structural node loss curtails information cascade reach from 27.01% down to 0.54%.

### 10.2 Future Scope
Potential future directions within SNA include:
1. Evaluating dynamic re-computation of centrality rankings during node removal.
2. Investigating threshold-based diffusion models (such as Linear Threshold).
3. Analyzing community detection algorithms to map modular cluster boundaries.

---

## 11. References

1. J. McAuley and J. Leskovec. *Learning to Discover Social Circles in Ego Networks*. In Neural Information Processing Systems (NeurIPS), 2012. SNAP Dataset: [https://snap.stanford.edu/data/egonets-Facebook.html](https://snap.stanford.edu/data/egonets-Facebook.html).
2. A.-L. Barabási and R. Albert. *Emergence of scaling in random networks*. Science, 286(5439):509–512, 1999.
3. P. Erdős and A. Rényi. *On the evolution of random graphs*. Publication of the Mathematical Institute of the Hungarian Academy of Sciences, 5:17–61, 1960.
4. D. J. Watts and S. H. Strogatz. *Collective dynamics of 'small-world' networks*. Nature, 393(6684):440–442, 1998.
5. L. C. Freeman. *A set of measures of centrality based on betweenness*. Sociometry, 40(1):35–41, 1977.
6. R. Albert, H. Jeong, and A.-L. Barabási. *Error and attack tolerance of complex networks*. Nature, 406(6794):378–382, 2000.
7. D. Kempe, J. Kleinberg, and É. Tardos. *Maximizing the spread of influence through a social network*. In Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pages 137–146, 2003.
8. F. T. Liu, K. M. Ting, and Z.-H. Zhou. *Isolation Forest*. In 2008 Eighth IEEE International Conference on Data Mining, pages 413–422, 2008.

---
*End of Report.*
