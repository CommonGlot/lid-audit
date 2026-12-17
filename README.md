# lid-audit

Skills and scripts for auditing the GlotLID training corpus: finding new data, deciding where each label goes, and testing a change.

## Skills

- `skills/lid-data-discovery`: where to find text, reading big datasets, checking the language, cleaning, the per-language report.
- `skills/lid-corpus-audit`: the data/, pending/, small/ and drop/ rules, merges, contamination, decontamination, naming.
- `skills/lid-evaluation`: benchmarks, own test sets, the family proxy A/B, FPR checks, Common Crawl as a test bed, screens and full trains.

To use them with Claude Code, copy the folders under `skills/` into `.claude/skills/`.

## Scripts

- `dataset_lid_report.py`: run a LID model over a new dataset; per language: corpus folder, recall, top predictions.
- `family_proxy.py`: small fastText A/B on one label and its neighbours, with and without new data.
- `proxy_score.py`: recall, precision, pulled-in lines and F1 per label for a proxy run.
- `joint_decide.py`: per-label decisions (add, data, pending, drop) from a joint proxy over a whole dataset.
- `decontam_scan.py`: find benchmark sentences inside the corpus (dry run).
- `corpus_check.py`: run a trained model and GlotScript over its own training files; per-file disagreements.
- `fpr_audit.py`: per-label pull audit of a labelled Common Crawl snapshot (script misses, CLD2 disagreement).
- `zxx_build.py`, `zxx_testset.py`, `zxx_eval.py`: web noise labels (markup, URLs, code by type) from Common Crawl and their test.
- `crawl_prefix.py`: polite crawl of one site under a path prefix.

## Contributing

Issues and pull requests are welcome.
