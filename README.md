# Multi-Objective Submodular Maximization with Differential Privacy

This repository implements and evaluates the DP-MULTIGREEDY and DP-BICRITERIA algorithms for two representative multi-objective submodular maximization problems:

- **Maximum Coverage**: evaluated on the DBLP and Flickr datasets.  
- **Facility Location**: evaluated on representative location datasets.  

These algorithms demonstrate both effectiveness in maximizing objectives and preservation of differential privacy.

---

## Directory Structure

- `data/`: Sampled `.pkl` datasets for lightweight reproduction. To reduce repository size, the original datasets have been processed into compact sample files.  
- `coverage/`: Algorithm implementations for the maximum coverage problem.  
- `location/`: Algorithm implementations for the facility location problem.  

---
