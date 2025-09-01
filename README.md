Comparison of Data-Efficient PINNs and Classical Methods for Maxwell’s Equations

This repo contains MATLAB code for a PEC cavity experiment comparing a PINNs surrogate with a standard FDTD reference, plus a data-efficiency study (FULL vs HALF physics points).

Files:
	•	PINNs_3D_current.m — trains the PINNs model and saves fields on a 3D grid, loss curves, and small logs.
	•	fdtd_3D.m — runs a Yee-grid FDTD on the same domain and saves fields on its staggered grid.
	•	compare_PINNs_vs_FDTD.m — quantitative PINNs vs FDTD comparison with alignment, time pairing, and metrics.
	•	compare_full_vs_half.m — quantitative FULL vs HALF comparison for the data-efficiency study.

All .mat outputs store an EM or EMData struct with fields
Ex,Ey,Ez,Hx,Hy,Hz,x,y,z,t.

Requirements
	•	MATLAB R2022b+ (Deep Learning Toolbox recommended for dlnetwork)
	•	CPU works; GPU is optional.
	•	Scripts use a fixed RNG seed for reproducibility.

Quick start
	1.	Train PINNs (FULL).
Open PINNs_3D_current.m and run it as is. It will save a PINNs result .mat and loss plots.
	2.	Run FDTD.
Run fdtd_3D.m to produce the FDTD reference .mat.
	3.	Compare PINNs vs FDTD.
Open compare_PINNs_vs_FDTD.m and set the two filenames at the top:
fnA = 'PINNs_3D.mat';   % PINNs file
fnB = 'FDTD_3D.mat';    % FDTD file

Run the script. It:
	•	infers staggered axes,
	•	interpolates B→A via trilinear interpolation,
	•	pairs time frames within a small tolerance,
	•	filters near-zero reference frames,
	•	computes RMSE, NRMSE, L2rel, cosine, gain-adjusted errors (gNRMSE, gL2rel), amplitude ratio (kappa), and global gain (alpha*).
Outputs: metrics_time_series.csv, metrics_summary.csv, plus plots.

Data-efficiency experiment (FULL vs HALF)

Goal: minimise time-to-solution while maintaining accuracy.
	1.	Make a FULL run.
  In PINNs_3D_current.m, keep the default physics batch:
  B_PHYS = 10000;  % FULL
  Run and save as PINNs_3D_full.mat.
  
	2.	Make a HALF run.
  Change only the physics batch size:
  B_PHYS = 5000;   % HALF
  Keep the same seed, architecture, gates, anchors, schedules, sampling, and normalisation.
  Run and save as PINNs_3D_half.mat.
  
	3.	Compare FULL vs HALF.
  Run compare_full_vs_half.m. It evaluates both directions (A=FULL ref, A=HALF ref) and writes:
	•	metrics_time_series_*.csv
	•	metrics_summary_*.csv
	•	plots in folders named by the tag (default data_eff_full_vs_half/)

Decision read-outs (from the summaries and time-series):
	•	Shape: cosine and gain-adjusted errors (gNRMSE, gL2rel)
	•	Scale: global gain alpha* and median amplitude ratio kappa
	•	Stability: look for consistent behaviour after near-zero filtering

Outputs you should see
	•	Loss curves: loss_components_static.*, loss_weighted_static.*, loss_total_static.*
	•	Training log: history.csv
	•	Field movies (mid-z slices): *_evolution_*.mp4/.gif (if enabled)
	•	Comparison CSVs and plots as noted above

Notes
	•	If your saved filenames differ, just edit fnA/fnB at the top of the comparison scripts.
	•	The comparison code handles staggered locations automatically and always maps B→A before measuring.
