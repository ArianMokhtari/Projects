# ROSE-RAG — second-revision companion material

Additional selected reproducibility materials for **ROSE-RAG: Robust Sequential Evidence Acquisition for Agentic Retrieval-Augmented Generation under Source-Model Ambiguity**, covering the second revision's manuscript Sections 6.12–6.14 and Supplementary Sections S10–S12.

The original [v0.1.3 selected reproducibility release](https://github.com/ArianMokhtari/Projects/releases/tag/v0.1.3) (source commit `ddc9c31`) remains a separate, unchanged release. This folder does not replace the first-revision algorithms, numerical inputs or results.

## Quick start — offline verification

Use Python 3.12 and NumPy (the recorded verification environment additionally contains pandas and SciPy). Dependencies are listed in `requirements.txt`. From this folder, preferably in a working copy:

```bash
python audit/verify_package.py
python audit/reproduce_DEV10.py inputs
python audit/reconcile.py
```

The latter two scripts recompute selected descriptive summaries, paired uncertainty calculations, and counts from archived outputs. They rewrite their generated JSON outputs in `audit/`. They do not execute external retrieval, generation, QA judging, fitting or an API call. The historical numerical records, including adverse and unresolved comparisons, are preserved.

## Contents and evaluation scope

| Supplement | Materials | Reproduction scope |
|---|---|---|
| S10 — controlled applicability | `notebooks/DEV11_controlled_applicability_v1.0.1.ipynb`; DEV-11 archive in `inputs/` | Self-contained synthetic runner; 100 new synthetic instances, 13,200 method/regime/prior/loss rows; full saved output. HCR has the lowest mean risk at equal regime weights among ten deployable methods in this controlled family, but not uniformly across mixtures or under worst-regime evaluation. |
| S11 — real-retrieval development diagnostics and bounded pilot | DEV-03B, DEV-03F, DEV-04, DEV-05, DEV-06, DEV-07 and DEV-12 archives; `calibration_inputs/`; selected original implementation notebooks in `source_archive/` | Offline reaggregation of recorded development diagnostics, frozen model evidence and anonymized pilot outcomes. The actual acquisition involved 499 D-Tune questions and three distinct interfaces. The 12-cluster D-Validate pilot compares initial answers with fixed Retrieve All, not adaptive HCR. No independent full real-QA policy evaluation or official Test reproduction is claimed. |
| S12 — scalable planning | `scalability/` and DEV-09 archive in `inputs/` | Complete saved product-channel planning tables, frozen fixtures, synthetic instances and benchmark scripts. Exact comparisons through 10 sources and bounded approximations through 32; timings vary by hardware. |

### Fresh offline numerical runs (optional)

- Open the DEV-11 notebook in Jupyter with the listed dependencies. Run all cells; it creates a checkpointed run directory and an output ZIP. It is an offline synthetic study, not a QA benchmark. A targeted NumPy indexing repair was made in the public runner (v1.0.1); the study design and numerical results recorded in the historical archive are unchanged. Expect a new protocol hash/output directory.
- To regenerate S12's numerical data, copy `scalability/` to a separate working directory and execute `python benchmark.py` followed by `python shortlist.py`. These scripts write output files and may take time. Hardware-dependent timings need not match saved outputs.

The notebooks in `source_archive/` are for method inspection. Their launch cells are disabled and they do **not** constitute an executable full reproduction on public inputs. Re-enabling live notebooks could invoke providers and incur charges. The original source code and archived results have distinct validation statuses.

## Provenance and availability

`inputs/` contains nine source output archives used by the final offline scientific audit. Seven are byte-identical to the recorded author/output archives; two have explicitly documented public projections that omit internal narrative files, not numerical records. `provenance.json` records original and distributed hashes, omitted members, and notebook-publication changes. All distributed members are covered by the package manifest; each input archive also has its own member manifest. Additional frozen calibration/solver archives are included separately.

Raw benchmark questions, passages, model answers, adjudication payloads, private caches and credentials are not distributed. The public materials contain numerical aggregates, synthetic fixtures, anonymized pilot records, selected implementation code and recorded methodology. Third-party benchmark content and models remain subject to their own terms. No general new license is granted. See the parent package's `RIGHTS.md`; requests for additional supporting material may be directed to the corresponding author.

## Verification status

In an offline verification environment (Python 3.12.16; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0), the published numerical consolidation exactly matched its recorded reference after accounting for the two projected archive hashes. The final reconciliation checked all 13,200 controlled rows, all 231 grid points plus the equal-weight reference, the 131 strict-best / 59 simultaneously supported grid points, and all 12 pilot rows. The repaired DEV-11 aggregation was also checked directly against the saved rows and matched the reported grid counts and simultaneous intervals. A full fresh solver run or a fresh real-retrieval experiment was not performed for this package assembly.
