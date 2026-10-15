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
| **[Student 1 Name]** | [Roll No 1] | **Module 1**: Dataset & Topology | Dataset acquisition, pipeline setup, global & local metric computation, degree distribution, and network visualization. |
| **[Student 2 Name]** | [Roll No 2] | **Module 2**: Network Growth Models | Implementation of Erdős–Rényi and Barabási–Albert models, comparative topology, and growth mechanism analysis. |
| **[Student 3 Name]** | [Roll No 3] | **Modules 3 & 4**: Anomalies & Resilience | Multi-feature extraction, Isolation Forest outlier detection, percolation and node-removal resilience experiments. |
| **[Student 4 Name]** | [Roll No 4] | **Module 5**: Diffusion & Report | Independent Cascade simulation across intact/degraded graphs, cross-module synthesis, and report compilation. |

---

## Abstract

Social network structures dictate both information dissemination capacity and systemic vulnerability to localized disruptions. This project investigates the structural topology, growth dynamics, anomalous nodes, failure resilience, and information transmission properties of real-world human social connectivity using the Stanford Network Analysis Platform (SNAP) Facebook Combined Ego Networks dataset ($N = 4,039$, $E = 88,234$). 

First, structural analysis reveals that the network possesses a scale-free heavy-tailed degree distribution ($k_{\max} = 1,045$) coupled with high local clustering ($C = 0.6055$), simultaneously exhibiting small-world and preferential attachment properties. Second, comparative evaluation against synthetic models demonstrates that while the Erdős–Rényi random model fails completely ($C = 0.0108$, $k_{\max} = 67$), the Barabási–Albert model reproduces hub emergence ($k_{\max} = 522$) but severely underestimates triadic closure ($C = 0.0382$), proving that human sociality requires both preferential attachment and community homophily. Third, structural anomaly detection via scikit-learn's Isolation Forest isolates 61 structural outliers (1.51%), categorizing extreme hubs and inter-community articulation bridges. Fourth, resilience testing under progressive node removal (0% to 30% in 5% increments) reveals extreme robustness to random failure (retaining 66.36% connectivity at 30% removal) but catastrophic fragility to targeted betweenness attacks, where removing merely 5% of bridge nodes shatters the largest connected component to 29.96%. Finally, Independent Cascade simulations ($p = 0.03$, 40 runs per scenario) demonstrate that initiating diffusion from the primary hub reaches 27.01% of the network, whereas topological degradation from a 10% hub attack cripples diffusion reach to just 0.54%. These findings illustrate the fundamental trade-off between scale-free efficiency and targeted structural vulnerability in social infrastructures.

---

## 1. Introduction

Complex networks serve as the foundational representation for interconnected systems across biological, physical, technological, and social domains. In online social networks such as Facebook, LinkedIn, and X (formerly Twitter), vertices represent individual human actors, and edges represent mutual acquaintances, social ties, or communication channels. Understanding the topology of these graphs is not merely of academic curiosity; it directly informs how opinions propagate, how fake news spreads, how communities organize, and how networks degrade under targeted attacks or structural attrition.

Social networks possess distinct topological characteristics that differentiate them from classical random graphs. Foremost among these are:
1. **Scale-Free Property**: The presence of power-law or heavy-tailed degree distributions where most individuals have modest social circles, while a small elite group of "hubs" possesses thousands of connections.
2. **Small-World Phenomenon**: A low average shortest-path length between arbitrary pairs of nodes combined with high local clustering (transitivity).
3. **Community Modularity**: Dense localized cliques connected by sparse inter-community bridges.

This project delivers a multi-faceted investigation into the stability, growth, anomalies, and dynamical spreading behavior of the Stanford SNAP Facebook Combined Ego dataset, addressing the central question: **How fragile is a social network, and how do structural bottlenecks govern its resilience?**

---

## 2. Problem Statement

Modern social platforms and distributed communication systems face constant operational disruptions, ranging from user churn, account bans, and coordinated disinformation takedowns to cyber-attacks targeting influential super-spreaders. While theoretical models assert that scale-free networks exhibit high error tolerance against random failures, real-world social graphs are organized into modular, overlapping ego communities. 

The core problems addressed in this investigation are:
1. **Topological Characterization**: What are the exact macro and micro structural properties of real-world Facebook friendship graphs?
2. **Generative Model Fidelity**: Can classical graph growth models (Erdős–Rényi random graphs or Barabási–Albert preferential attachment) accurately capture the statistical properties of human social networks?
3. **Structural Outlier Isolation**: How can unsupervised machine learning detect structural anomalies (bridges, super-connectors) without reliance on behavioral or text data?
4. **Failure and Attack Vulnerability**: To what extent does the network resist random failure versus targeted attacks on hubs (degree) versus attacks on bridges (betweenness centrality)?
5. **Impact on Dynamic Information Diffusion**: How does network structural degradation impair the ability of information to cascade across the population?

---

## 3. Project Objectives

The project executes five structured modules designed for clarity, reproducibility, and academic rigor:
1. **Module 1: Network Analysis & Visualization**: Load the Stanford SNAP Facebook network, calculate baseline topological metrics (nodes, edges, average degree, density, clustering, transitivity, components), and generate clean visualizations of degree distributions and network sub-structures.
2. **Module 2: Network Growth Model Comparison**: Generate synthetic Erdős–Rényi and Barabási–Albert graphs matching the node count and average degree of the Facebook dataset, systematically comparing their degree distributions, transitivity, and assortativity.
3. **Module 3: Structural Anomaly Detection**: Represent every node using degree, clustering coefficient, and approximate betweenness centrality, applying Isolation Forest to identify topological outliers.
4. **Module 4: Network Resilience Analysis**: Quantitatively evaluate network fragmentation by measuring the relative size of the Largest Connected Component ($|LCC|/N_0$) across random node removal (10 runs), targeted degree attack, and targeted betweenness attack from 0% to 30% node removal.
5. **Module 5: Information Diffusion Simulation**: Implement the Independent Cascade (IC) model ($p = 0.03$, 40 trials per strategy) comparing spread reach from a random seed, the top hub, and the top hub in a degraded network.

---

## 4. Dataset Description

The empirical evaluation utilizes the **Facebook Combined Ego Networks** dataset provided by the Stanford Network Analysis Platform (SNAP).

* **Official Dataset Page**: [https://snap.stanford.edu/data/egonets-Facebook.html](https://snap.stanford.edu/data/egonets-Facebook.html)
* **Direct Archive Download**: [https://snap.stanford.edu/data/facebook_combined.txt.gz](https://snap.stanford.edu/data/facebook_combined.txt.gz)
* **Data Nature**: Undirected, unweighted static graph of verified mutual Facebook friendships collected through survey participants using a dedicated Facebook application.
* **Component Structure**: The dataset represents the aggregated union of 10 individual ego networks (centered on survey participants 0, 107, 348, 414, 686, 698, 1684, 1912, 3437, and 3980), containing both intra-ego connections and inter-ego friendship links.
* **Important Clarification**: The dataset contains exclusively structural topology (who is friends with whom). It does not contain time-stamped interaction histories, posts, or messages. Consequently, dynamic processes such as information diffusion are rigorously modeled through stochastic simulation.

---

## 5. Methodology and Mathematical Formulations

### 5.1 Topological Metrics (Module 1)
Let the social network be modeled as an undirected, unweighted graph $G = (V, E)$, where $V$ is the set of vertices ($|V| = N$) and $E$ is the set of edges ($|E| = E$).

1. **Degree ($k_i$) and Average Degree ($\langle k \rangle$)**:
   The degree $k_i$ of node $i$ is the number of incident edges. The average degree is:
   $$\langle k \rangle = \frac{1}{N} \sum_{i \in V} k_i = \frac{2E}{N}$$

2. **Network Density ($D$)**:
   The proportion of potential connections that actually exist:
   $$D = \frac{2E}{N(N - 1)}$$

3. **Local Clustering Coefficient ($C_i$)**:
   Measures the probability that two neighbors of vertex $i$ are themselves connected:
   $$C_i = \frac{2 e_i}{k_i(k_i - 1)}$$
   where $e_i = |\{(j, k) \in E : j, k \in \mathcal{N}_i\}|$ is the number of edges between neighbors of $i$. The network-wide average clustering is:
   $$C = \frac{1}{N} \sum_{i=1}^N C_i$$

4. **Global Transitivity ($T$)**:
   Defined as the fraction of transitive triplets:
   $$T = \frac{3 \times \text{Number of Triangles in } G}{\text{Number of Connected Triples of Vertices}}$$

5. **Connected Components and Relative LCC Size**:
   A connected component is a maximal subgraph in which any two vertices are connected by a path. The largest connected component is denoted $LCC$. The relative LCC fraction is:
   $$S = \frac{|LCC|}{N_0}$$

### 5.2 Network Growth Models (Module 2)

1. **Erdős–Rényi (ER) Model $G(N, p)$**:
   Each of the $\binom{N}{2}$ possible edges is included independently with fixed probability:
   $$p = \frac{2E}{N(N-1)}$$
   The degree distribution follows a binomial distribution, which in the limit of large $N$ approaches a Poisson distribution:
   $$P(k) = e^{-\langle k \rangle} \frac{\langle k \rangle^k}{k!}$$
   Expected clustering is independent of degree and equals the connection probability: $\mathbb{E}[C_{ER}] = p$.

2. **Barabási–Albert (BA) Model**:
   Models growth and preferential attachment. Starting with a small seed graph, at each time step a new vertex arrives with $m$ edges ($m \approx \langle k \rangle / 2$). The probability $\Pi(i)$ that the new vertex connects to an existing vertex $i$ is proportional to $i$'s current degree:
   $$\Pi(i) = \frac{k_i}{\sum_{j \in V} k_j}$$
   This yields a stationary power-law degree distribution:
   $$P(k) \sim k^{-\gamma}, \quad \text{with } \gamma \approx 3$$

### 5.3 Structural Anomaly Detection via Isolation Forest (Module 3)
To detect topological outliers without parametric assumptions, each node $i$ is transformed into a 3D feature representation:
$$\mathbf{x}_i = \left[ k_i, \, C_i, \, B_i \right]^T \in \mathbb{R}^3$$
where:
* $k_i$ is degree centrality.
* $C_i$ is local clustering coefficient.
* $B_i$ is betweenness centrality, defined as the proportion of all shortest paths passing through node $i$:
  $$B_i = \sum_{s \neq i \neq t} \frac{\sigma_{st}(i)}{\sigma_{st}}$$
  Due to the $O(N \cdot E)$ computational complexity of exact Brandes betweenness, we employ randomized approximate betweenness centrality using $k = 150$ pivot vertices, yielding high empirical correlation with exact values in a fraction of the compute time.

**Isolation Forest Algorithm**:
An ensemble of $T = 100$ isolation trees randomly selects a feature and a split value between the feature's minimum and maximum. Outlier instances $\mathbf{x}$ inhabit sparse regions of feature space and are isolated close to the root of the tree, resulting in a short path length $h(\mathbf{x})$. The anomaly score $s(\mathbf{x}, n)$ is:
$$s(\mathbf{x}, n) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(n)}}$$
where $c(n) = 2 \ln(n - 1) + 0.5772156649 - \frac{2(n-1)}{n}$ is the average path length of unsuccessful searches in a Binary Search Tree. Scores close to 1 indicate definitive anomalies; scores $< 0.5$ indicate normal instances. We configure contamination $\alpha = 0.015$ (top 1.5% structural outliers).

### 5.4 Network Resilience Analysis (Module 4)
We evaluate the structural breakdown of the graph under progressive node fraction removals $f \in \{0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$:
1. **Random Removal**: A uniform random subset of size $n_f = \lfloor f \cdot N_0 \rfloor$ is removed. To guarantee statistical validity, we execute 10 independent trials and compute sample mean $\mu_{rand}(f)$ and standard deviation $\sigma_{rand}(f)$.
2. **Targeted Degree Attack**: Nodes are removed in descending order of initial degree $k_i$ (hub decapitation).
3. **Targeted Betweenness Attack**: Nodes are removed in descending order of initial betweenness $B_i$ (bridge disruption).

The response variable is the relative size of the largest connected component:
$$S(f) = \frac{|LCC(f)|}{N_0}$$

### 5.5 Information Diffusion: Independent Cascade Model (Module 5)
The Independent Cascade (IC) model (Kempe, Kleinberg, Tardos, 2003) simulates stochastic contagion:
* **State Space**: Each node $v \in V$ is either *Inactive* or *Active*.
* **Initial Condition**: At time $t = 0$, a seed node $s$ is activated ($A_0 = \{s\}$).
* **Propagation Rule**: At step $t \ge 1$, each newly activated node $u \in A_{t-1} \setminus A_{t-2}$ makes a single attempt to activate each inactive neighbor $v \in \mathcal{N}_u \setminus A_{t-1}$ with transmission probability $p = 0.03$. Attempts are mutually independent.
* **Irreversibility**: Once activated, a node remains active permanently.
* **Termination**: The cascade terminates when no new nodes are activated ($A_t = \emptyset$).

We execute 40 independent simulations across three experimental conditions:
* Condition 1: Random seed node in the intact network.
* Condition 2: Primary hub (Node 107) in the intact network.
* Condition 3: Primary hub in the degraded network (after 10% targeted degree removal).

---

## 6. Implementation Architecture

The project is implemented in standard Python 3.12 adhering to strict modularity, reproducibility, and clarity.

```
SNA Project/
├── data/
│   └── facebook_combined.txt.gz      <- Stanford SNAP dataset (auto-downloaded)
├── results/
│   ├── fig1_network_visualization.png <- Core backbone & ego-network visualization
│   ├── fig2_degree_distribution.png   <- Linear histogram & log-log distribution
│   ├── fig3_model_comparison.png      <- Real vs ER vs BA comparison plots
│   ├── fig4_structural_anomalies.png  <- Isolation Forest outlier scatter plots
│   ├── fig5_network_resilience.png    <- Resilience curves (Random vs Deg vs Bet)
│   ├── fig6_information_diffusion.png <- Cascade reach bar chart & step progression
│   ├── table1_network_summary.csv     <- Baseline topological metrics
│   ├── table2_model_comparison.csv    <- Real vs ER vs BA comparison metrics
│   ├── table3_structural_anomalies.csv<- All 61 flagged outlier nodes & features
│   ├── table4_resilience_analysis.csv <- Numerical percolation resilience table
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

All values reported below reflect the actual computational outputs generated by the analysis pipeline.

### 7.1 Module 1: Baseline Network Topology
The Stanford SNAP Facebook graph was downloaded, verified, and parsed into an undirected NetworkX graph.

#### Table 1: Summary Statistics of the Facebook Combined Ego Network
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
*Figure 2: Degree distribution of the Facebook network. (Left) Linear scale histogram indicating strong right-skewness with mean degree 43.7 and median degree 25.0. (Right) Log-log plot illustrating heavy-tailed, power-law-like scaling characteristic of scale-free networks.*

![Figure 1: Network Visualization](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig1_network_visualization.png)
*Figure 1: Structural network visualization. (Left) The 35-core network backbone ($k \ge 35$, 1,023 nodes, 39,267 edges) colored by local clustering coefficient, illustrating dense interconnected community cores. (Right) The 1-hop ego network of primary hub Node 107 (1,046 nodes, 27,820 edges) highlighting localized clustering.*

### 7.2 Module 2: Network Growth Model Comparison
We generated an Erdős–Rényi graph $G(N=4039, p=0.010820)$ and a Barabási–Albert preferential attachment graph $BA(N=4039, m=22)$ to benchmark against the real Facebook graph.

#### Table 2: Comparative Structural Metrics Across Network Models
*(Generated and saved in `results/table2_model_comparison.csv`)*

| Network Model | Nodes ($N$) | Edges ($E$) | Avg Degree ($\langle k \rangle$) | Max Degree ($k_{\max}$) | Density ($D$) | Clustering ($C$) | Transitivity ($T$) | Assortativity ($r$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Facebook** | **4,039** | **88,234** | **43.69** | **1,045** | **0.010820** | **0.6055** | **0.5192** | **+0.0636** |
| **Erdős–Rényi (Random)** | 4,039 | 87,553 | 43.35 | 67 | 0.010736 | 0.0108 | 0.0108 | +0.0031 |
| **Barabási–Albert (Scale-Free)** | 4,039 | 88,374 | 43.76 | 522 | 0.010837 | 0.0382 | 0.0366 | -0.0111 |

![Figure 3: Growth Model Comparison](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig3_model_comparison.png)
*Figure 3: Synthetic vs. empirical network comparison. (Left) Log-log degree distribution overlay showing that ER has an exponential cutoff, BA displays pure power-law scaling, and Real Facebook displays a heavy-tail with distinct ego-hub bumps. (Right) Clustered bar chart highlighting the orders-of-magnitude difference in clustering coefficient ($C = 0.6055$ vs $0.0108$ and $0.0382$).*

#### Model Comparison Insights:
1. **The ER Failure**: While the ER model precisely matches edge density, its Poisson degree distribution prevents the emergence of any hub ($k_{\max} = 67$ vs real $1,045$). Furthermore, its clustering coefficient ($C = 0.0108$) is 56 times lower than the real network.
2. **The BA Partial Success**: The BA model reproduces the emergence of dominant hubs ($k_{\max} = 522$) via preferential attachment. However, BA generates a tree-like local structure with low triadic closure ($C = 0.0382$).
3. **The Social Network Signature**: Real human networks are characterized by **triadic closure (homophily)**: "friends of friends become friends." Neither simple preferential attachment nor uniform randomness captures this duality; real networks require hybrid mechanisms incorporating local clustering rules onto preferential attachment frameworks.

### 7.3 Module 3: Structural Anomaly Detection
The Isolation Forest was fitted onto the standardized 3D feature matrix $[k_i, C_i, B_i]$. At a contamination threshold of $\alpha = 0.015$, exactly 61 nodes were identified as structural outliers.

#### Table 3: Top 10 Flagged Structural Anomalies and Feature Profiles
*(Generated and saved in `results/table3_structural_anomalies.csv`)*

| Node ID | Degree ($k$) | Clustering Coeff ($C$) | Approx Betweenness ($B$) | Isolation Score | Structural Archetype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **107** | 1,045 | 0.0490 | 0.49807 | -0.2101 | **Dominant Super-Hub**: Controls ~50% of all shortest paths |
| **1684** | 792 | 0.0448 | 0.35758 | -0.2056 | **Major Ego Hub**: High brokerage, low clustering |
| **1912** | 755 | 0.1055 | 0.22958 | -0.2033 | **Major Ego Hub**: High connectivity across multiple circles |
| **3437** | 547 | 0.0322 | 0.20560 | -0.2028 | **Major Ego Hub**: Key community gateway |
| **0** | 347 | 0.0420 | 0.15332 | -0.1960 | **Primary Ego Node**: Extensive inter-cluster bridges |
| **348** | 229 | 0.1230 | 0.03411 | -0.1636 | **Secondary Hub**: Dense intra-cluster connectivity |
| **860** | 2 | 0.0000 | 0.05046 | -0.1597 | **Critical Bridge**: Degree of only 2, but vital topological bottleneck |
| **698** | 68 | 0.1313 | 0.09327 | -0.1584 | **Ego Hub**: Intermediate bridge |
| **1085** | 66 | 0.2438 | 0.14087 | -0.1461 | **High-Brokerage Connector**: High betweenness despite low degree |
| **563** | 91 | 0.1849 | 0.05324 | -0.1452 | **Cluster Broker**: Links sub-communities |

![Figure 4: Structural Anomalies](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig4_structural_anomalies.png)
*Figure 4: Unsupervised structural outlier detection via Isolation Forest. (Left) Degree vs. Clustering Coefficient highlighting the distinct separation of super-hubs (high $k$, low $C$). (Right) Betweenness Centrality vs. Degree revealing high-brokerage bridge nodes (such as Node 860 and Node 1085) with disproportionate network influence relative to degree.*

#### Interpretation of Structural Outliers:
* **Super-Hubs**: Nodes 107, 1684, and 1912 have massive connectivity ($k > 700$) and low clustering because their neighbors belong to distinct social groups that do not know each other.
* **Structural Bottlenecks / Articulation Points**: Node 860 has a degree of only 2, yet exhibits a betweenness of $0.0505$. It sits directly on the shortest paths connecting two otherwise isolated network clusters. 
* *Ethical Note*: These nodes reflect topological uniqueness, **not** illicit activity, bots, or fake accounts.

### 7.4 Module 4: Network Resilience Analysis (The Main Experiment)
We tested network breakdown under random failure versus targeted attacks.

#### Table 4: Network Resilience and Largest Component Fraction ($|LCC|/N_0$)
*(Generated and saved in `results/table4_resilience_analysis.csv`)*

| Fraction Removed ($f$) | Nodes Removed | Random Failure (Mean LCC $\pm$ Std) | Targeted Degree Attack (LCC) | Targeted Betweenness Attack (LCC) |
| :--- | :--- | :--- | :--- | :--- |
| **0.00 (0%)** | 0 | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 |
| **0.05 (5%)** | 201 | 0.9433 $\pm$ 0.0135 | 0.9282 | **0.2996** |
| **0.10 (10%)** | 403 | 0.8885 $\pm$ 0.0160 | 0.8779 | **0.2154** |
| **0.15 (15%)** | 605 | 0.8322 $\pm$ 0.0201 | 0.7017 | **0.1956** |
| **0.20 (20%)** | 807 | 0.7774 $\pm$ 0.0227 | 0.6581 | **0.1760** |
| **0.25 (25%)** | 1,009 | 0.7262 $\pm$ 0.0205 | 0.4382 | **0.1552** |
| **0.30 (30%)** | 1,211 | 0.6636 $\pm$ 0.0433 | 0.4008 | **0.1347** |

![Figure 5: Network Resilience Curves](file:///c:/Users/marmi/Downloads/SNA%20Project/results/fig5_network_resilience.png)
*Figure 5: Network resilience under node removal. Random node failure exhibits smooth linear degradation, maintaining over 66% connectivity at 30% removal. Targeted degree attack causes substantial erosion after 15% removal. Targeted betweenness attack causes catastrophic collapse at merely 5% node removal, shrinking the LCC from 100% to under 30%.*

#### Resilience Findings and Percolation Mechanics:
1. **The Random Error Resilience**: Social networks exhibit high tolerance to random outages. Because the degree distribution is right-skewed, a randomly chosen node is almost certainly a peripheral leaf node with degree near 25. Removing 1,211 random nodes (30%) leaves the giant component with 2,680 interconnected nodes (66.36%).
2. **Degree Attack Dynamics**: Targeted hub removal gradually hollows out the dense cores. The LCC remains relatively intact up to 10% removal ($S = 0.8779$), before suffering accelerated decline at 15% ($S = 0.7017$), 25% ($S = 0.4382$), and 30% ($S = 0.4008$).
3. **The Catastrophic Fragility of Betweenness Attacks**: Removing just 5% of the highest-betweenness nodes drops the giant component to **29.96%**, and 10% drops it to **21.54%**.
   - *Why is betweenness attack far more devastating than degree attack?*
   In an ego-network union, high-degree hubs are mostly local to their respective ego clusters. In contrast, the nodes with highest betweenness centrality are the **inter-community bridges** linking disparate ego clusters together. Eliminating these critical articulation points fractures the global network into isolated, disconnected islands, causing immediate macroscopic disintegration.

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
1. **Influence Maximization of Hubs**: Initiating a cascade from Node 107 reaches on average 1,091 individuals (27.01% of the entire network) in 19.2 steps. With degree $k = 1,045$, the expected direct first-step activations alone equal $1045 \times 0.03 \approx 31.4$ seeds, which promptly penetrate multiple surrounding ego clusters.
2. **High Variance of Random Seeds**: A random seed achieves an average reach of 9.98%, but exhibits enormous standard deviation ($\sigma = 523.82$). When a peripheral leaf is selected, the cascade dies within 1–3 steps; when a well-connected node is selected by chance, the cascade can gain significant traction.
3. **Paralysis of Diffusion in Degraded Graphs**: In the 10% degraded network, even seeding the most connected remaining node (Node 3830) yields an average reach of only 21.8 nodes (0.54%). 
   - *Conclusion*: Structural resilience directly dictates dynamic operational capacity. Network fragmentation halts information flow, isolating populations into closed informational silos.

---

## 8. Discussion

### 8.1 The Dual Nature of Social Topologies
Our empirical findings illustrate a fundamental structural duality. The Facebook network is remarkably resilient against accidental attrition: over 90% of nodes can be considered "redundant" from the perspective of global connectivity. However, this same topological efficiency creates extreme centralization:
* Node 107 participates in nearly 50% of all shortest paths in the graph.
* Removing the top 201 betweenness bridges (5%) severs the network into dozens of isolated components.

### 8.2 Real-World Implications
1. **Disinformation Mitigation**: Content moderation algorithms should prioritize monitoring high-betweenness bridge nodes rather than solely high-follower hubs. While hubs amplify messages locally within an echo chamber, bridge nodes facilitate the cross-ideological transmission of narratives between distinct echo chambers.
2. **Infrastructure Hardening**: In communication networks and peer-to-peer overlays, redundancy must be deliberately engineered between distinct clusters to avoid single points of failure.
3. **Epidemiological Interventions**: In epidemic spreading across human contact networks, targeted quarantine of inter-community travelers (bridges) is exponentially more effective at preventing global pandemics than randomly distributed isolation measures.

---

## 9. Limitations

1. **Static Graph Assumption**: The SNAP dataset represents an aggregated snapshot of friendships. In reality, social ties are dynamic, edge weights vary based on interaction frequency, and relationships evolve over time.
2. **Fixed Centrality Rankings in Resilience Analysis**: To keep computation tractable, node removal rankings were computed once on the initial graph. In adaptive attacks, recalculating betweenness dynamically after each node removal typically accelerates network collapse even further.
3. **Simulated Independent Cascade Dynamics**: While the Independent Cascade model is a foundational benchmark in algorithmic social network analysis, human information sharing is influenced by cognitive biases, message sentiment, topic relevance, and complex contagion thresholds (where multiple exposures are required for adoption).

---

## 10. Conclusion and Future Scope

### 10.1 Conclusion
This undergraduate mini-project conducted a rigorous, multi-tiered analysis of the Facebook Combined Ego Networks dataset. We successfully executed all five modules:
1. Verified baseline structural properties, identifying scale-free hub behavior ($k_{\max} = 1,045$) and high clustering ($C = 0.6055$).
2. Demonstrated the inadequacy of classical random (ER) and preferential attachment (BA) models to capture both triadic closure and heavy-tailed degree distributions simultaneously.
3. Utilized Isolation Forest to isolate 61 structural outliers without supervised labels, identifying critical bridges and super-connectors.
4. Experimentally proved that social networks are robust to random failures (66.36% connectivity at 30% node loss) but catastrophically fragile to betweenness bridge attacks (collapsing to 29.96% connectivity at only 5% node loss).
5. Demonstrated that structural fragmentation suppresses dynamic cascade reach by over 98%, bridging topological structure with dynamical processes.

### 10.2 Future Scope
Future extensions of this research include:
1. **Adaptive Attack Strategies**: Evaluating dynamic re-ranking of betweenness centrality after each node removal.
2. **Complex Contagion & Linear Threshold Models**: Simulating multi-exposure social threshold models (Centola & Macy, 2007) to study behavioral adoption thresholds.
3. **Community Detection & Overlap**: Applying the Louvain algorithm or Infomap to mathematically delineate the boundaries of the 10 constituent ego clusters.
4. **Temporal Network Analysis**: Analyzing temporal edge timestamp logs to examine how triadic closure unfolds over time.

---

## 11. References

1. **Dataset Source**: J. McAuley and J. Leskovec. *Learning to Discover Social Circles in Ego Networks*. In Neural Information Processing Systems (NeurIPS), 2012. SNAP Dataset: [https://snap.stanford.edu/data/egonets-Facebook.html](https://snap.stanford.edu/data/egonets-Facebook.html).
2. **Network Science Foundations**: A.-L. Barabási. *Network Science*. Cambridge University Press, 2016.
3. **Scale-Free Growth & Preferential Attachment**: A.-L. Barabási and R. Albert. *Emergence of scaling in random networks*. Science, 286(5439):509–512, 1999.
4. **Random Graphs**: P. Erdős and A. Rényi. *On the evolution of random graphs*. Publication of the Mathematical Institute of the Hungarian Academy of Sciences, 5:17–61, 1960.
5. **Small-World Networks**: D. J. Watts and S. H. Strogatz. *Collective dynamics of 'small-world' networks*. Nature, 393(6684):440–442, 1998.
6. **Centrality Metrics**: L. C. Freeman. *A set of measures of centrality based on betweenness*. Sociometry, 40(1):35–41, 1977.
7. **Fast Betweenness Algorithms**: U. Brandes. *A faster algorithm for betweenness centrality*. Journal of Mathematical Sociology, 25(2):163–177, 2001.
8. **Network Resilience Under Attack**: R. Albert, H. Jeong, and A.-L. Barabási. *Error and attack tolerance of complex networks*. Nature, 406(6794):378–382, 2000.
9. **Percolation on Scale-Free Graphs**: R. Cohen, K. Erez, D. ben-Avraham, and S. Havlin. *Resilience of the Internet to random breakdowns*. Physical Review Letters, 85(21):4626, 2000.
10. **Information Diffusion Models**: D. Kempe, J. Kleinberg, and É. Tardos. *Maximizing the spread of influence through a social network*. In Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pages 137–146, 2003.
11. **Isolation Forest for Anomaly Detection**: F. T. Liu, K. M. Ting, and Z.-H. Zhou. *Isolation Forest*. In 2008 Eighth IEEE International Conference on Data Mining, pages 413–422, 2008.
12. **Complex Contagions**: D. Centola and M. Macy. *Complex contagions and the weakness of long ties*. American Journal of Sociology, 113(3):702–734, 2007.

---
*End of Report.*
