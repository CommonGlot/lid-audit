---
name: lid-corpus-audit
description: Rules for deciding where text and labels go in the GlotLID corpus (data/, pending/, small/, drop/), when to merge, how to find and remove contamination, test-set decontamination, duplicates, noise labels, file naming, commits, and the self-check of a trained model on its own data. Use when adding a source, moving or merging a label, cleaning a file, or acting on weak labels after a full train.
---

# LID corpus audit

## 1. Folders

| Folder | Holds | Trained |
|---|---|---|
| `data/LABEL/` | text that passed the checks (lid-evaluation skill) | yes |
| `pending/LABEL/` | real text below our standard: untested, no benchmark or own test yet, failed a proxy without stealing | no |
| `small/LABEL/` | pending labels with too little text (< 1,000 lines) | no |
| `drop/LABEL/` | labels that hurt others: FPR > 1e-5 in the FPR pool, or a close sibling that takes a benchmarked label's lines | no |

pending/, small/ and drop/ keep the text: a label moves back to data/ when new data or a new test makes it pass.

## 2. Where new text goes

For each language L of a new source (after the discovery skill's cleaning):
1. **Find L's label.** `iso639-3_Script` (script by GlotScript). Check that the text is L (dataset tags can be wrong).
   If data/ already files L under another label (`X_src+L.txt`), or L is a member of a merged macrolanguage, it goes
   in as `X_source+L.txt` (follow existing merges). Check macrolanguage membership against SIL.
2. **L in data/:**
   - the current model already does well on the new text (recall >= 0.90, no confusion): use it as an evaluation
     set, not training;
   - the model does badly: find why (section 4) - the dataset's tag is wrong (fix nothing in data; note it), a
     spelling or domain we lack (add it as a new file beside the old ones), or a sibling sink (section 3). Add it,
     then a family proxy; keep only if it passes.
3. **L in pending/, small/ or drop/:** add the file to that folder's label, then a family proxy with L, every label
   L's lines are predicted as, and close relatives. Passing the proxy moves the whole label to data/.
4. **L new to the corpus:** pending/ (small/ under 1,000 lines). Then the same proxy; passing -> data/.
5. Before any of this, look the label up in the label-attempts list (labels tried before and why they failed).

## 3. Label rules

- **Support well or exclude.** A label is judged on independent benchmarks or an independent own test set, not on
  its own split. Not supporting is better than bad supporting.
- **Precision over recall.** A small language next to a big one: high precision with low recall is fine; low
  precision is not. For new low-resource labels FPR must stay near zero.
- **Close pairs.** A label with benchmark data is never sent to pending/ or drop/ to fix a confusion (keep hrv/bos,
  ind/zsm, urd/hin in Latin separate). Unbenchmarked partners may be merged or dropped if they steal lines.
- **Merge only what mixes.** Merge two labels only when benchmarks show they cannot be told apart. Surviving label,
  in order: benchmark standing, more data, more speakers. The other comes in as `+CODE`. One label per language:
  never both a macrolanguage and its members.
- **Both orthographies.** When a benchmark uses a spelling we lack, add text in that spelling as an extra file;
  keep the old one.
- **Never trust one LID as judge.** Combine models with vocabulary, function words and markers.
- **Creoles and pidgins:** clean only clear noise; lexifier-like sentences are often real.
- **zxx (noise) labels:** judge by how many real-language lines they pull (FPR), never by zxx recall.
- **Benchmarks we do not own** are fixed in the evaluator only.

## 4. Finding contamination (per weak label and per label it takes lines from)

1. Source vote: sample each file; independent LIDs vote (each only on labels it knows). Whole file out only when
   > 50% of its lines are flagged; line removal only with several signals together.
2. Own-split errors traced to their file.
3. Big-language leaks and contact-language lines (section 5).
4. The same text under two labels (>= 30% shared lines): keep it under the true label only.
5. Mined web data: drop Bible sites and domains (>= 20 lines) where the model gives the label < 50%; cap templates.
6. Dialect or standard markers for close siblings; train a sibling only on lines with evidence.
7. A better LID as judge where it beats us.
8. Unicode form: if NFC vs NFD input changes accuracy by >= 0.10, add a copy in the other form (`-nfd`, `-nfc`).

## 5. Cleaning rules for any new file

- **Contact language:** drop a line when most of its words are vocabulary of the region's big language (Spanish,
  English, French, Portuguese, Russian, ...) not found in the label's other files, or when LID-176 gives that
  language with p >= 0.5 and >= 30% of the words are its function words. Check the false-alarm rate on the label's
  existing files and read the dropped lines.
- **Script:** GlotScript majority script must match the tag (>= 0.9 of lines).
- **Duplicates:** no text twice in the corpus. Dedup against data/, pending/, small/, drop/ and across labels; a
  line under two labels stays only under the true one.
- **Decontamination:** remove test sentences of FLORES+ devtest, UDHR+ (all), SmolSent, NTREX and BOUQuET (not
  CommonLID), under any label. Exact: the whole line equals a test sentence of >= 6 words (20 characters for
  scripts without spaces). Copy or piece: a contiguous run >= 10 words (40 characters) covering >= 80% of the test
  sentence or of the training line. "Near" matches are reported, never removed. `scripts/decontam_scan.py`.
- **Noise goes to its label:** cleaned-out lines are not deleted when a zxx label fits (symbols -> zxx_Zsym, code ->
  zxx_Code, math -> zxx_Zmth, OCR junk -> zxx_<Script>); only binary junk is deleted.
- Moved lines become a new file in the target label (`LABEL_src-2.txt`), never appended to an existing file.

## 6. Names, LICENSE, commits

- `data/LABEL/LABEL_source.txt`; several files of one source: `-1`, `-2`; `-suffix` only for text we generated
  (`-nfd`, `-plain`, `-frspell`); `+CODE` only for merges. zxx files are named by content type.
- Credit the original source, never an aggregator; Bible text is credited to the website.
- LICENSE: one short bullet per source. Cleanups never edit LICENSE. README configs are `data/LABEL/*.txt`.
- Commit with git as the project's bot identity; short messages; at most 50 files per commit, grouped by source.
  Files over 10 MiB are LFS with their own `.gitattributes` line.
- Any licence is fine for research use. Never ask data owners to send data; if it is downloadable use it, otherwise
  crawl the same kind of text.

## 7. Self-check: the trained model on its own training data

After every full train, run the model and GlotScript over every training file (`scripts/corpus_check.py`). A model
agrees with its own data too readily, so each disagreement is a strong hint. Per file: lines whose top-1 is another
label at p >= 0.5, lines with p < 0.3, lines outside the label's script, markup lines. Sort files by these counts and
read samples before acting. What it found:
- **Source side of parallel data.** Mined or aligned text (JW, MT560, Bible pairs) often holds the other side:
  French/English in Kpelle files, Swahili in a Swati file, Portuguese in Kabuverdianu, Spanish in Quechua. Drop with
  the contact-language rule at p >= 0.8 plus function words (>= 2 hits and >= 15% of words, or >= 1 hit at p >= 0.95).
- **Alignment marks** (`<Moses>`, `<127>:<4>`) in MT-derived files: unwrap the text and drop what is left of the marks.
  They taught one label that angle brackets mean that label.
- **Wrong file label**: a whole file of a sibling language (Kituba filed as Kongo, Latin-script lines in an
  Arabic-script file). Move it to its true label as a new file.
- **Code and OCR junk inside web text** (encyclopedic and newspaper corpora): code lines go to zxx_Code, list,
  reference and date fragments (p < 0.3) are dropped.
- **Synthetic n-gram files** (random readable strings) can become sinks for mojibake; remove them when a web test
  shows the label pulling real text.
- **Random fill files for rare scripts** (random text in the script, topping a label up to 10k lines) are only a
  stand-in: once a label has real text (>= 1,000 lines or >= 10,000 words), move the fill file to excluded/. Pages
  of other scripts that still land on such labels are script misses: gate them with GlotScript, not with data.

The model is wrong on many close pairs, so a sibling call alone never removes a line. Read 10-20 dropped lines per
file first. Seen so far: the model was right on kin->run, lug->nyn, nno->nob, dty->npi (the lines were Kirundi,
Runyankore, Bokmal, Nepali) and wrong on hyw->hye (Western Armenian in classical spelling), kmr->diq (real Kurmanji),
arz->arb (Egyptian forms such as مش, ده), lzh->cmn (real Classical Chinese), grc->ell (polytonic Koine). Apply the
sibling cut only to the pairs the samples confirm; elsewhere only drop lines going to English or a zxx label.
For each `-nfd` copy, drop the same lines (match on NFC).

## 8. Web noise labels

Markup, templates, URLs and code from web pages are noise labels built from Common Crawl lines with no prose
(`scripts/zxx_build.py`: no run of >= 4 plain words, code lines nearly all ASCII, <= 20 lines per site and type, no
emails, URL queries cut): zxx_Html (tags, templates, shortcodes), zxx_Url (URLs, paths), zxx_Code by type. Test on
held-out WET files (`scripts/zxx_testset.py`, `scripts/zxx_eval.py`): share of each type caught, and prose lines
pulled per 200k. Lines of a few words plus a long URL go to zxx_Url; strip URLs before line-level LID when that matters.

## 9. Open findings to audit

Leads from the self-check and the web test that still need evidence (markers, a second LID, a proxy):
- close sisters with large shares of their training lines called the sibling: ndo->kua 14%, meu->hmo 8%,
  nnb->koo 6%, nde->zul 6%, gug->nhd ~45%, cly->cya 36%;
- yue lines in standard written Chinese (mixed: some are Cantonese, some are not);
- hrv->bos, nds->gos and kin/run in other sources than the one cleaned;
- labels that pull other languages in the web test (lid-evaluation section 7) before their training data is checked.
