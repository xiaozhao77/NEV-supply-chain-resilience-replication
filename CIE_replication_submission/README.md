# Replication package for the NEV data-governance game

Run with Python 3.13.5. Install the pinned dependencies with
`python -m pip install -r requirements.txt`, then run `sh run_all.sh`.
Set PYTHON to the interpreter path if needed. Results are written to results/.
All experiments use scenario inputs, model time, and dimensionless payoff units.

- parameters.json records the four Figure 2–3 scenario vectors. The inherited figure-specific inputs are defined in the copied scripts in legacy/. The fully expanded vectors, initial values and plotting horizons are exported to figure_cases.csv.
- run.py reconstructs the strategic-profile payoffs, checks the replicator gains and computes eigenvalues, the simplex region, 6,859-point grids, rank sensitivity and policy exit.
- reproduce.py reuses the legacy plotting functions and replaces their clipped ODE integrator with the independently implemented DOP853 log-odds solver. Old fig4–fig11 correspond to manuscript Figures 2–9. The old robustness and ranking panels correspond to Figures 10 and 11.
- Every Figure 2–11 and the four extensions has PDF, PNG and SVG output. Figure case data, sampled trajectories, eigenvalues and extension results are included as CSV. Stage numbers 1–4 denote baseline, reputation-oriented, policy-oriented and joint-incentive; allocation stage 5 withdraws all policy payoffs from stage 4. Corner 0 denotes unresolved under the numerical criterion.
- Each basin row gives the time-5 endpoint and labels at times 5, 10 and 100. Final classification applies a distance threshold of 1e-4, an ODE residual threshold of 1e-5 and strict negativity of the corner eigenvalues. Time-100 basin checks use relative tolerance 1e-9. Other integrations use 1e-8. Absolute log-odds tolerance is relative tolerance divided by 100.
- The global experiment uses 2,048 Latin hypercube rows and seed 20261207. Sampled independent factors and ranges are in run.py. The joint share design maps independent uniform latent variables to a Dirichlet(1,1,1) distribution. Spearman correlations measure associations and are conditional on the ranges and dependent shares. The binary outcome denotes classification as E8 by time 10.
- Legacy scripts are copied for provenance and can be run independently. They write beside themselves. The verified scripts write to results/. Font fallback can change layout across operating systems.
