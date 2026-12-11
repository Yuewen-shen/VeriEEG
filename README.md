# VeriEEG

Code and extended version for the AAAI-27 paper

**VeriEEG: A Verifiable Framework for Faithful EEG Report Generation and Its Trust Root**
Yuewen Shen, Mianxiong Dong, Kaoru Ota

- **Extended version (paper + appendix):** [VeriEEG_extended.pdf](VeriEEG_extended.pdf)
- **Code:** the `verieeg/` package (verification core)

## Layout

```
verieeg/
  schema.py            evidence objects, claims, verdicts, support predicate
  config.py            thresholds and constants used in the paper
  ladder.py            verification ladder (C1-C4) and pool re-execution
  defense.py           corroboration defense
  views.py             multi-view certificate and calibration
  attacks_frozen.py    frozen attack suite
  attacks_adaptive.py  adaptive attacks
  metrics.py           UCR / FSR and per-record scoring
  stats.py             bootstrap and paired sign-flip tests
scripts/
  selftest.py          unit-level self test of the verification core
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/selftest.py
```

The verification core depends only on `numpy`; it operates on evidence objects and claims,
regardless of how those were produced.

## Citation

```bibtex
@inproceedings{shen2027verieeg,
  title     = {VeriEEG: A Verifiable Framework for Faithful EEG Report Generation and Its Trust Root},
  author    = {Shen, Yuewen and Dong, Mianxiong and Ota, Kaoru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
