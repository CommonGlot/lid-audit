---
name: lid-evaluation
description: How to test a change to the GlotLID corpus or a GlotLID model - benchmarks, scoring rules, our own test sets when no benchmark exists, the fast family proxy A/B, false-positive (FPR) checks, Common Crawl as a test bed, the paired 60M screen and the full train. Use before any label moves into data/, after adding or cleaning data, and after every full train.
---

# LID evaluation

Order of evidence, cheapest first: **family proxy** (minutes) -> **FPR pool** -> **paired 60M screen** -> **full
train**. A corpus change needs a passing proxy (or screen) before it is committed to data/, and a full train before
it counts as done. Numbers from a smaller step never replace the next step.

## 1. Benchmarks and scoring rules

- Benchmarks (scored with lid-eval): FLORES+ devtest, UDHR (udhr-lid built from UDHR+), CommonLID, SmolSent,
  NTREX-128, BOUQuET. Views: `full`, `words5`, `chars20`. FLORES+ dev is training data; never report it.
- Report only labels the model supports. Codes the corpus merges into a label (`LABEL_src+CODE.txt`) are scored as
  that label (`label_map.tsv`). Unsupported languages are listed apart, never in the headline.
- Matched protocol: classes follow the model's granularity; a gold macro the model splits is correct for any member.
- A benchmark mislabel is fixed only in the evaluator ("also correct" or a relabel in lid-eval `matches.json`,
  with evidence), never in the benchmark and never by changing our data. Example: BOUQuET `pbs_Latn` is Northern
  Pame, so its lines also accept `pmq_Latn`.
- Read 20 gold lines before trusting a benchmark cell where every model fails.

## 2. Our own test set (when no benchmark has the language)

A held-out split from the same source as training overstates support: never use it alone. Use, in this order:
1. **A held-out split of an independent dataset** (another source, domain and speakers), e.g. the dev and test
   splits of a speech-transcript corpus. Only its train split may enter the corpus; dev/test stay out and are added
   to the decontamination test sets.
2. **Cross-source split**: train on sources A, test on source B of the same label (Bible -> school book), then swap.
3. Score whole texts and short pieces (12-word chunks, or `words5`/`chars20`), since real input is short.

Check the test text is the language it claims before using it: glottocode, words shared with known texts,
character 3-gram cosine against our files of every candidate code. Dataset tags can be wrong.

## 3. Family proxy A/B (the fast test)

Not an update of the big model: a complete small fastText trained from scratch on one family, twice.
- **Labels**: the target, every label the model predicts for the target's lines, close relatives (same branch,
  same region, same script), the contact languages (Spanish, English, French, ...). 10-30 labels.
- **Data per label**: all files of that label, at most CAP lines (300k), then every label sampled to its share in
  the full train (`--temp-all`: 1/T = 0.3 upsample: `CAP * (n / n_max) ** 0.3`; small labels repeated up to it).
- **Recipe**: as the release model (softmax, dim 96, 2 epochs, lr 0.8, char n-grams 2-5, 2M buckets, crop/norm
  0.15 when the trainer supports it), minCount scaled down. 1-2 minutes per model on 30 threads.
- **Arms**: A = current corpus; B = A plus the new files (several labels at once with `label=path;label=path`; a
  label absent from A is new in B). Same sampling seeds, 3 training seeds per arm.
- **Test lines**: every benchmark line of the family's labels, a sample of other labels' lines (false positives),
  and the own test set (section 2). `scripts/family_proxy.py`, scored by `scripts/proxy_score.py`.
- Seed noise in a family proxy is about 1-2 F1 points; a gain smaller than that is no gain.

**Pass (label may go to data/)**, all of:
- target precision >= 0.99 on every line it is predicted for (own test set and benchmarks of the family);
- target recall on the own test set: high is good, low is acceptable (precision over recall), but a label that
  catches almost nothing (< 0.5 on whole texts) is not supported - keep it pending;
- lines of other labels pulled into the target: none beyond seed noise, on benchmarks and own tests;
- no neighbour with a benchmark loses more than seed noise in F1;
- for a new label next to an existing one: the neighbour's precision rises or stays (the new label must take back
  its own lines, not the neighbour's).
Failing labels stay in pending/ (real text) or go to drop/ (they steal lines).

**Joint proxy for a big new dataset** (hundreds of labels): one run instead of one per family. Labels = every
dataset label + every label the model predicts for its lines + the contact languages (about 700 labels, 30M lines,
~30 min per model on 30 threads). Arm B adds the dataset's train split to every label at once (`--new-dir`, one
`LABEL.txt` per label; for pending/small/drop labels the file also holds the label's corpus text). Test lines: the
benchmarks of all these labels (<= 200 per benchmark and label) + the dataset's held-out split (<= 300 per label).
`scripts/joint_decide.py` gives each label its decision with these rules:
- labels in data/: recall in A >= 0.90 -> the set stays a test set only; recall up by >= 0.05 with precision and
  benchmark recall kept and <= 2 benchmark lines pulled -> add; otherwise no add (its file goes to drop/ when it
  pulls lines, else pending/);
- other labels: the pass rules above (precision >= 0.99, recall >= 0.5, <= 2 pulled benchmark lines) -> data/;
  precision < 0.90 or > 2 pulled lines -> drop/; otherwise pending/ (small/ under 1,000 lines).
A joint run sums all additions, so its list of benchmarked labels that lose F1 also holds losses from labels that
are then rejected; read each label's own `pulled`/`steals` columns. The paired 60M screen still follows.
- A label with no held-out split in the dataset gets one: hold out speakers (1 when there are 1-3, else 25%), or
  the last 20% of lines for a single speaker, and rerun those labels in a small follow-up proxy. Those speakers stay
  out of training.
- A merge is tested like this too: arm A with both labels, arm B with the smaller one filed under the bigger as
  `+CODE`; merge when the surviving label's benchmark P/R hold (Gambian Wolof into Wolof: wol BOUQuET recall
  0.985 -> 0.995, precision unchanged).
- Check that every planned label really got its data in arm B (train sizes in the log) before reading results. Worked example: Central Pame `pbs`
(1,258 lines) next to Northern Pame `pmq`: without pbs, pmq precision on Pame speech was 0.44 (all Central Pame
fell into pmq); with pbs, pbs precision 0.985, recall 0.76 (whole segments), pmq recall -0.5 points.

## 4. FPR pool (new low-resource labels)

Before a new label goes into a full model: train with it and predict a large pool of other-language lines (all
benchmarks, full and 5-word views, supported and unsupported gold languages; about 3M lines). FPR above 1e-5
(more than ~30 of 3M lines called the new label) sends the label to drop/. Own-split precision must be >= 0.99.

## 5. Paired 60M screen, then full train

- Paired screen: two 60M-line upsamples (same alpha 0.3, same seed), corpus with and without the change, trained
  side by side. Judge targets by per-label P/R; everything else by counts of labels that drop or gain against
  noise (identical runs differ in ~130 labels by >= 0.03 F1).
- Full train: the full upsample (each label max(pool, 0.3-temperature share), no cap on repeats), the release
  recipe. Only this says where the model stands against other LIDs.

## 6. After every full train: weak labels

Evaluate the new model and all competitor LIDs on every benchmark; per (label, benchmark, view) flag:
- WEAK: F1 < 0.80;
- BEHIND: another LID is 5+ points better;
- LOW_P: precision < 0.80 (our label is a sink);
- LOW_R: recall < 0.70;
- SPLIT_GAP: own split >= 0.95 but benchmark < 0.80;
- ALL_FAIL: every model < 0.50 (check the benchmark first).

The flagged labels are the work list for the lid-corpus-audit skill.

## 7. Common Crawl as a test bed

Benchmarks are clean sentences; the web is not. Labelling a fresh Common Crawl snapshot (WET text) with the model
shows which labels pull text of other languages, at real frequencies. No gold labels are needed:
- per page: lines repeated >= 3 times in one WET file removed (boilerplate), GlotScript script counts, top-3 labels;
- a page goes to its label only when the label's script covers >= 0.2 of its letters; otherwise it is a certain
  error (`script_miss`) and goes to `und_<script>`;
- per label (`scripts/fpr_audit.py`): pages, median score, share with score < 0.5, script misses, and pages where CC's
  own CLD2 tag names another language that is not a macrolanguage or member of the label (`macro.tsv`, from the SIL
  macrolanguage table). Rank by script miss + CLD2 disagreement relative to the label's page count: a small label
  with many pulled pages is a sink;
- read 20 pages of each flagged label, then trace the cause into its training files (corpus-audit section 7).
Found this way: an English-in-Braille label pulling GBK mojibake Chinese (a synthetic n-gram file), a Kpelle label
pulling pages with angle brackets (alignment marks in its training data).
Code pages: the zxx_Code label takes pages that are mostly code. Re-label each line of such a page; when one real
label holds >= 0.5 of the characters and its script fits, the page belongs to that language.
