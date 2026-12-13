---
name: lid-data-discovery
description: Finding and importing new text for LID training - where to look for a language, how to read big datasets cheaply, how to tell which language a text really is, crawling, cleaning and the per-language report that sends each language to the audit. Use when a label is weak, a language is missing, an issue asks for a language, or a new multilingual dataset appears.
---

# LID data discovery

## 1. Where to look

Look first for text in the domain where the label fails (chat, web, law, speech), then anything:
1. Web corpora: FineWeb-2, HPLT, GlotCC, MADLAD (with the domain audit of the corpus-audit skill).
2. Wikipedia and Incubator; Tatoeba; OPUS (subtitles, OPUS-100, CCAligned, ...); UD treebanks; national corpora.
3. Hugging Face: search datasets by ISO code, language name and glottocode; read the dataset card's language list.
   Speech corpora carry transcripts (e.g. `facebook/omnilingual-asr-corpus`: 348 languages, spontaneous speech,
   CC-BY-4.0, train/dev/test).
4. Papers on the language (grammars, corpora, dictionaries with example sentences).
5. Bible sites (eBible, Bible.is, YouVersion, ScriptureEarth); government and NGO school books; community and
   radio sites; localisation projects.
6. Crawl a site ourselves when nothing is downloadable: `scripts/crawl_prefix.py` (one host, one path prefix,
   respects robots.txt and crawl-delay, a descriptive user agent).

Any licence is acceptable for research use. Never ask owners to send data. Downloadable -> use; else crawl.

## 2. Reading big datasets cheaply

- List files with the hub API (`/api/datasets/<id>/tree/main?recursive=1`, follow the `Link: next` header).
- Read only the text columns of parquet files with HTTP range requests (pyarrow + fsspec, `columns=[...]`):
  a 0.5 TB audio corpus has a few hundred MB of text. Keep the dataset's splits.

## 3. Which language is it really?

Tags in datasets are often wrong (BOUQuET `pbs` is Northern Pame `pmq`; script tags in large multi-language test sets). Evidence:
- the glottocode and the publisher; the text's own name for the language;
- words shared with texts of known language; markers the language has and its neighbour lacks;
- character 3-gram cosine against our files of every candidate code;
- the current model's predictions (a hint, never a judge on its own);
- GlotScript for the script.

## 4. Cleaning

Extract text only, strip annotations (`<noise>`, `[laugh]`, speaker tags), NFC, one text per line, drop very short
lines (< 4 words, or < 20 characters for scripts without spaces). Legacy-font PDFs: build the character map from one
rendered page and check it on words of the language. Then the corpus-audit skill's cleaning rules: contact
language, script check, duplicates, decontamination, noise to zxx.

## 5. Per-language report

`scripts/dataset_lid_report.py LINES.jsonl CORPUS_TREE MODEL.bin OUT.tsv` gives, per dataset label: where the label
is in the corpus (data, pending, small, drop, merged into another label, new), whether the model has it, recall and
the top predictions. This table is the input to the corpus-audit placement rules:
- in data and recall >= 0.90: evaluation set only;
- in data and recall below: why? (wrong tag, missing spelling or domain, sibling sink) -> add as a new file +
  family proxy;
- pending/small/drop: add, proxy with its predicted labels and relatives, pass -> data/;
- new: pending/ (small/ < 1,000 lines), proxy, pass -> data/.
Keep a held-out split of the new dataset out of training as an own test set (lid-evaluation skill).
