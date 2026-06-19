Endpoint reweighting identities with overlap diagnostics

This repository contains the numerical data-generation and figure-reproduction scripts for the study:

Endpoint reweighting identities with overlap diagnostics for free energy differences in strongly coupled open systems
Mohammad Rahbar and Christopher J. Stein

The work develops exact equilibrium endpoint identities for free-energy differences in strongly coupled open systems described by the Hamiltonian of mean force (HMF). The central result expresses the HMF free-energy difference through exponential reweighting identities involving an explicit overlap factor, given by the chi-squared divergence between the initial and final system marginals.

The numerical calculations focus on the frozen-driving regime, where the system control parameter remains fixed while the system–environment coupling changes. A one-dimensional quartic system is coupled linearly to a harmonic environment and evolved under overdamped Langevin dynamics. The repository compares:

* exact HMF free-energy references obtained by numerical quadrature;
* conventional forward Zwanzig free-energy perturbation (FEP);
* trajectory-based endpoint estimators with explicit overlap diagnostics;
* recursive coupling-ladder implementations;
* standard BAR and MBAR reference estimators.

The figure sets are organized as independent, reproducible calculations. Each set contains a generation script that performs numerical sampling and saves a self-contained NumPy archive, and a plotting script that regenerates figures using only that archive.

Repository structure

figure_set_1/  Single-step coupling validation: exact reference, FEP, and trajectory endpoint estimator.
figure_set_2/  Finite-sample one-step endpoint validation and overlap reconstruction.
figure_set_3/  Recursive coupling-ladder validation with forward FEP and reduced estimators.
figure_set_4/  Recursive comparison of BAR, MBAR, and reduced estimators.

Reproducibility

Each numerical archive records the model, protocol, sampling, and random-seed parameters used in its associated figure set. The plotting scripts do not repeat sampling, numerical quadrature, Langevin propagation, BAR, or MBAR calculations.

Figure Set 1: Single-step endpoint validation

This figure set considers a direct switch from the uncoupled reference
state $C_0=0$ to a selected final coupling $C_f$.

The calculation compares the exact free-energy difference with forward
Zwanzig free-energy perturbation and a trajectory-based reduced endpoint
estimator. The positive reduced estimator is calculated and stored in the
numerical archive but is not included in the selected figures, matching
the original plotting workflow.

The generation script performs numerical integration, canonical sampling,
Langevin propagation, estimator evaluation, and direct figure generation.
It saves all plotted numerical data and parameters in a self-contained
NumPy archive.

The plotting script reads only the saved archive. It does not repeat
sampling, integration, or trajectory propagation.

Files

* main/generate_validation_data.py: performs the calculation and saves direct figures.
* plot/plot_validation_figures.py: reproduces figures from archived arrays.
* data/single_step_endpoint_validation.npz: numerical archive.
* parameters/published_parameters.txt: model and numerical parameters.
* figures/generated/: figures created during data generation.
* figures/reproduced/: figures created only from saved data.

Run

python figure_set_1/main/generate_validation_data.py
python figure_set_1/plot/plot_validation_figures.py









## Figure Set 2: Multi-sample-size endpoint validation

This figure set compares forward and backward free-energy perturbation
estimators with two reduced endpoint estimators for a one-dimensional
system coupled to a harmonic environmental coordinate.

The generation script performs the numerical sampling, evaluates the
estimators, saves all numerical arrays and parameters in a self-contained
NumPy archive, and writes the directly generated figures.

The plotting script reads only the saved `.npz` archive. It does not rerun
sampling or numerical integration. It regenerates the publication-style
figures from the archived numerical data.

### Files

- `main/generate_validation_data.py`: generates the numerical data archive
  and the direct figures.
- `plot/plot_validation_figures.py`: reproduces figures from the archive.
- `data/multi_n_endpoint_validation.npz`: self-contained numerical archive.
- `parameters/published_parameters.txt`: physical and numerical parameters.
- `figures/generated/`: figures created during numerical generation.
- `figures/reproduced/`: figures regenerated from the saved archive.

### Run

From the repository root:

```bash
python3 figure_set_2/main/generate_validation_data.py
python3 figure_set_2/plot/plot_validation_figures.py





Figure Set 3: Recursive endpoint validation

This figure set evaluates a recursive sequence of coupling increments.
Each adjacent pair of coupling values defines a local endpoint segment.

Forward and backward free-energy perturbation estimators use direct
equilibrium sampling at the local initial and final endpoints,
respectively. The reduced endpoint estimators use local
initial-equilibrium sampling followed by overdamped Langevin dynamics.

The generation script performs quadrature, sampling, trajectory
propagation, estimator evaluation, and figure generation. It saves all
arrays, parameters, and deterministic seed metadata in a self-contained
NumPy archive.

The plotting script reads only the saved archive. It does not rerun
sampling, quadrature, or dynamics. Its selected comparison omits
backward FEP from three reproduced plots, matching the supplied
plotting design.

Files

* main/generate_validation_data.py: generates the archive and direct figures.
* plot/plot_validation_figures.py: reproduces selected figures from saved data.
* data/recursive_endpoint_validation.npz: self-contained numerical archive.
* parameters/published_parameters.txt: physical and numerical parameters.
* figures/generated/: figures produced during numerical generation.
* figures/reproduced/: figures regenerated only from the archive.

Run

From the repository root:

python figure_set_3/main/generate_validation_data.py
python figure_set_3/plot/plot_validation_figures.py

The calculation uses deterministic random-number seeds. Repeating the
generation script with the same Python, NumPy, and Matplotlib environment
should reproduce the same numerical archive and figures.








Figure Set 4: Recursive BAR, MBAR, and reduced-estimator validation

This figure set compares three equilibrium or endpoint-based free-energy
routes along a recursive coupling ladder.

BAR samples both local segment endpoints. MBAR samples each coupling state
and estimates the cumulative free-energy difference from all sampled ladder
states. The reduced estimators use local initial-equilibrium sampling,
overdamped Langevin propagation, and final trajectory coordinates.

The generation script performs quadrature, equilibrium sampling, BAR and
MBAR estimation, trajectory propagation, and figure generation. It stores
the numerical arrays, random-seed metadata, and physical parameters in a
self-contained NumPy archive.

The plotting script reads only the archive. It does not rerun sampling,
quadrature, MBAR, BAR, or trajectory propagation.

Files

* main/generate_validation_data.py: generates numerical data and direct figures.
* plot/plot_validation_figures.py: reproduces figures from the archive.
* data/bar_mbar_recursive_endpoint_validation.npz: numerical archive.
* parameters/published_parameters.txt: calculation parameters.
* figures/generated/: figures made during numerical generation.
* figures/reproduced/: figures regenerated from saved data.

Run

python figure_set_4/main/generate_validation_data.py
python figure_set_4/plot/plot_validation_figures.py