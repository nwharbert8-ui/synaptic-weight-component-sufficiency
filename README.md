# Is synaptic weight a count?

Analysis code for the preprint *Is synaptic weight a count? A relational alternative to switch models of synaptic strength*.

**Author:** Drake H. Harbert
**Affiliation:** Inner Architecture LLC, Canton, OH
**ORCID:** [0009-0007-7740-3616](https://orcid.org/0009-0007-7740-3616)

---

## What this does

The molecular accounts of synaptic strength are discrete, and the quantity they act through is a count of anchored or released units. This analysis asks how much of measured synaptic strength such component-level quantities actually explain, and how much of the remainder is measurement error rather than biology.

It runs five tests on the Allen Institute Synaptic Physiology dataset:

| Test | Question |
|---|---|
| A | How much does release-site count alone explain, versus release probability and quantal amplitude? |
| B | Do the independently measured properties of the two partner neurons predict the strength of the connection between them? |
| C | Does cell subclass shift the population average while failing to predict an individual connection? |
| D | What share of the unexplained variance is measurement error rather than biology? |
| E | Does everything measurable, stacked together, close the gap? |
| F | Do the same predictors succeed on a target they should predict, and does fixing both cells' identity narrow the spread? |

## Key findings

- Release-site count alone explains approximately **10%** of the variance in synaptic strength.
- Everything measurable independently about the two partner neurons (fine transcriptomic subclass, cortical layer, intersomatic distance, thirteen intrinsic electrophysiological properties each) explains between **11% and 22%**, leaving three quarters to nine tenths unaccounted for.
- Cell subclass shifts the population average strongly (Kruskal-Wallis p ~ 1e-26) while predicting an individual connection poorly. Categorical component identity describes populations, not connections.
- Measurement error accounts for approximately **1.8%** of total variance, so roughly **98%** of the variance is genuine synapse-to-synapse biology rather than recording noise.
- Models that include the quantal parameters reach higher values, but those parameters are fitted to the same recordings as the outcome, so such models describe the synapse using measurements of the synapse rather than predicting a connection from its parts.
- 14 entries (0.67%) with fitted amplitudes as low as 1e-16 V are excluded as unphysical fit failures. This is documented in the code and materially affects the variance, so it is stated rather than silently applied.
- **Model-free control:** among 336 connections between two parvalbumin interneurons, where the identity of both cells is fixed, strength still spans **4.0-fold** across the interquartile range, against 4.3-fold for all 2,082 connections pooled. Fixing both partners' identity removes almost none of the variation, and this requires no model.
- **Honest negative:** the same predictors applied to each neuron's own intrinsic properties give a median cross-validated R2 of only 0.036, *lower* than for synaptic strength. Cell subclass is a weak predictor of continuous physiology generally, so the low value for synaptic strength is **not** distinctively low. This is reported in the preprint's Limitations rather than omitted.

Unexplained variance is not the same as information. These results establish that room exists for an account in which weight is not reducible to a count. They do not establish what occupies that room. See the preprint's Limitations section.

## Data

[Allen Institute Synaptic Physiology](https://portal.brain-map.org/connectivity/synaptic-physiology), release 2.1 (`synphys_r2.1_small.sqlite`, ~177 MB). The script downloads it automatically on first run.

Dataset reference: Campagnola L, Seeman SC, Chartrand T, Kim L, Hoggarth A, Gamlin C, et al. Local connectivity and synaptic dynamics in mouse and human neocortex. *Science*. 2022;375:eabj5861. doi:[10.1126/science.abj5861](https://doi.org/10.1126/science.abj5861)

## Reproducing

```bash
pip install -r requirements.txt
python synaptic_weight_component_sufficiency.py
python component_control_benchmark.py
```

One command, no manual steps. The database downloads on first run and is cached in `data/`. Outputs are written to `results/`. Random seed is fixed at 42 and all variance-explained values are five-fold cross-validated, so they reflect out-of-sample prediction rather than model fit.

Runtime is a few minutes after download, on a normal laptop.

## Outputs

- `results/component_sufficiency_results.json` — every value reported in the preprint
- `results/synapse_table.csv` — the joined per-synapse table used by all tests

## Dependencies

numpy, pandas, scipy, scikit-learn. `sqlite3` is used from the Python standard library.

## License

MIT. See [LICENSE](LICENSE).
