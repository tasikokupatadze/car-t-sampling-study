# When Stable Predictions Are Wrong

**Mathematical and Computational Analysis of Cell Sampling Uncertainty in CAR T-Cell Response Prediction**

Computational methods and negative results · v0.6.0

A score can become more repeatable as more cells are measured while remaining uninformative about response. We checked this in 35 infusion-product profiles from Li et al. and examined an annotation comparison in a separate 52-patient pretreatment blood study. These cohorts have different endpoints. The code is for research only.

![Mean score SD by cell depth and variance fractions](figures/22_noise_components.png)

## Main estimates

- At 1,500 cells the 26-feature logistic model had grouped Brier resolution of 0.0078, about 3.2% of the observed three-month CR variance. Its single-draw accuracy was 46.9% against a 57.1% majority baseline.
- The random forest sampling SD slope was −0.128 after removing the variance of seed means at each depth. Full-pool seed SD was 0.0306 probability units. Cell-sampling SD was zero at full recovery.
- In the blood study, switching between matched logistic and scANVI cell annotation changed forest AUROC by −0.009 with a conditional 95% interval of −0.082 to 0.054.
- The source-defined blood indicator identified 12 of 36 responders and zero of 16 nonresponders. The same people were used under each mapping. The observation requires independent validation.

## Quick check using public metadata

Use Python 3.12 with an isolated environment. Run commands from the repository root. The quick check only needs pandas, requests and SciPy. It downloads the GSE267097 metadata and prints the marker contingency table, exact intervals and both tests.

```bash
python -m pip install -r requirements.txt
python marker_quickcheck.py
```

## Primary analysis

Allow at least 7 GB of free disk for the primary inputs. The first command downloads the two versioned CELLxGENE matrices from the [Li atlas](https://cellxgene.cziscience.com/collections/d9a9760c-e43d-404d-86aa-447c9a1e9120). The study accession is [GSE241783](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE241783).

```bash
python download.py
python qc.py
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python primary.py
```

The primary script reruns the held-out models, sampling, response permutation controls, finite-population calculations, forest approximations, patient learning curves, technical-correlation sensitivity and calibration. It creates the five aggregate figures in this release and CSV files under CAR_T_study. The seed is 20261219. It uses patient bootstraps conditional on fitted models. Simulated power depends on a Gaussian copula model and the observed score ranks.

## Separate blood analysis

The [GSE267097 records](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE267097) supply the blood profiles. This branch needs several additional GB of disk and a second Python 3.12 environment with the versions in scanvi_versions.txt. Install the torch CPU build from the PyTorch CPU index. Set SCAN_PY to the absolute Python executable of that separate environment.

```bash
python fetch_metadata.py
python get_geo.py
python geo_prep.py
python rawclinical.py
python verify_marker.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$SCAN_PY" geo_models.py
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python blood.py
```

Compare raw downloads with RAW_SHA256SUMS.txt using sha256sum --check after both paths have run. A raw metadata UMI mismatch was observed even though barcode matching was exact. The blood analysis uses six broad groups. Reference annotation uses nine donors without evaluable response labels. scANVI sees a subset of the unlabeled query cells. The analysis is transductive. Refit cell assignments may differ across machines.

## Scope and licensing

This release contains the two main analysis scripts, preparation code and selected original aggregate figures. The exploratory six-patient transfer grid, historical model snapshots and published-score reanalysis are separate components of the research archive. Individual patient records, raw matrices and the executed private notebook are excluded. Local outputs can contain patient-level information and should stay out of version control.

The source code is licensed under [MIT](LICENSE). Original figures are licensed under [CC BY 4.0](figures/LICENSE.md). See [references](REFERENCES.md) for underlying studies and methods. Data rights remain with the original sources.
