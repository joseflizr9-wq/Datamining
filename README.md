# Datamining
# Pre-selecting harder: a variation of MSMP+

Duplicate detection of TV offers across web shops (`TVs-all-merged.json`: 1,624 offers, 4 shops,
387 cross-shop duplicate pairs). Two methods are compared:

- **MSMP+**: a faithful reproduction of Hartveld et al. (2018): one LSH index on title model words and
  value numbers, then MSM with the published title rules.
- **Alternative variant**: the same MSM, but a stricter pre-selection: two LSH indexes (rare title model
  words with their 4-character pieces, and spec tokens: brand, size, resolution, refresh rate, panel type),
  plus a refined title rule (conflict check before the cosine quick accept, with lenient conflict rules).

## Run

```
cd scripts
python main.py              # everything: Master.py (about 25 min, 5 bootstraps in parallel), then all figures
python main.py --plot-only  # only redraw figures and area-under-the-curve numbers from saved results
```

Requires Python 3 with `numpy`, `pandas` and `matplotlib`.

## Files

| File | What it does |
|---|---|
| `scripts/Master.py` | **All code behind the reported results**, in one file: data, brands, cleaning, both LSHs, MSM features, title similarity, hSim, clustering, bootstrap split, tuning, evaluation. Writes `results/master_results.csv`. |
| `scripts/main.py` | Runs `Master.py`, then the figure scripts below. |
| `scripts/paper_cutouts.py` | Paper figures (`figures/paper_fig1_pc_pq`, `paper_fig2_f1`, PDF copies in `paper/figures/`) and area under the curve (`results/auc.csv`). |
| `scripts/plot_paper_figures.py` | MSMP+ paper's Figs. 2-5 for both methods (`figures/paper_figures_msmp_vs_ours.png`). |
| `scripts/plot_variant2_f1.py`, `plot_variant2_f1_star.py` | Test F1 and F1* against the fraction of comparisons. |
| `paper/paper.tex` | The paper (Springer LNCS, `llncs.cls` included). |

The other scripts (`pipeline_evaluation.py` with `lsh.py`, `msmp_plus.py`, `msm_features.py`,
`msm_title.py`, `clustering.py`, ...) are the original module version of the same pipeline plus earlier
experiments (other variants, k, separate r per index). `Master.py` was checked to give identical results
to the module version for both methods.

## Protocol

- **Split:** 5 bootstraps; products (model IDs) drawn with replacement, stratified by duplicate /
  non-duplicate product, so all offers of a product are on the same side (about 63% train, rest test).
- **LSH settings:** MSMP+ r in {2, ..., 8, 10, 12}; Alternative variant r in {2, 3, 4, 5, 6, 8, 10, 12, 15,
  20, 30, 60} (k = 120, same r for both indexes); plus "all pairs" (no LSH).
- **Tuning:** per r and bootstrap, gamma, alpha, mu and epsilon jointly by training F1 of the clusters;
  reported on the test set.
- **Clustering:** single linkage up to epsilon; distance infinity for pairs from the same shop, of different
  brands, or not found by LSH.

## Results (test set, mean of 5 bootstraps)

| | Best F1 (r, fraction of comparisons) | F1, all pairs |
|---|---|---|
| MSMP+ | 0.547 (r = 4, 19%) | 0.511 |
| Alternative variant | 0.689 (r = 20, 0.45%) | 0.603 |

Area under the PQ curve over the range both curves cover (fraction 0.0044 to 1): 28% larger for the
Alternative variant (`results/auc.csv`).
