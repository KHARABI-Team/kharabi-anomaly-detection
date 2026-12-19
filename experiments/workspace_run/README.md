Development-workspace results (Linux, 2 CPU cores; bottle, cable, tile). Kept under new names so that unzipping over
an existing KHARABI folder never replaces the official-data results in experiments/results.csv and latency.csv.
results_workspace.csv  - experiments 1-3 (threshold metrics and CIs quoted in the report come from here)
latency_workspace.csv  - single-image latency with the PyTorch search (report section 6)
latency_faiss_backend_previous.csv - the earlier FAISS-backend timing, for comparison
anomalib_bottle.json   - Anomalib 2.7.1 cross-check on bottle
