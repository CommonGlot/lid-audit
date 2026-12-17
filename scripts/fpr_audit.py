#!/usr/bin/env python3
"""Which GlotLID labels pull pages of other languages? Audit of GlotCC-V2 label data (no gold labels).
  fpr_audit.py LABELS_GLOB OUT_PREFIX [--min-pages 20]
Per label (pages with a label, >= 20 letters):
  pages, share of all pages, median score, low (<0.5) score share;
  script_miss: share with label_script_share < 0.2 (the page is not written in the label's script: certain errors);
  cld2_other: share where CC's CLD2 gives one language first that is a different language than the label, and that
    language is not a macro/member of the label (only for pages where CLD2 gives a code we can compare);
  pulled: the top CLD2 languages of those pages (label Y pulls language X), with counts.
cld2_has_lang: CLD2 knows the label's language (else cld2_other only says what CLD2 thinks).
other_hi: such pages with score >= 0.5.
suspicion = script_miss + cld2_other (both against the label's own pages). Sorted by suspicion, then by pages, so big
labels with high rates and small labels made mostly of other languages are on top.
Writes OUT_PREFIX.tsv (all labels) and OUT_PREFIX.pull.tsv (label, cld2 language, pages, share of label).
"""
import argparse, glob
import polars as pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("out")
    ap.add_argument("--min-pages", type=int, default=20)
    ap.add_argument("--macro", default="macro.tsv", help="tsv macro<TAB>member, no header (ISO 639-3 macrolanguages)")
    a = ap.parse_args()
    files = sorted(glob.glob(a.labels))
    df = pl.scan_parquet(files).select("label", "score", "letters", "label_script_share", "cc_languages") \
        .filter(pl.col("label").is_not_null() & (pl.col("letters") >= 20)).collect()
    total = len(df)
    df = df.with_columns(
        lang=pl.col("label").str.split("_").list.first(),
        cld=pl.col("cc_languages").str.split(",").list.first().fill_null(""))
    same = pl.col("cld") == pl.col("lang")
    if a.macro:
        m = pl.read_csv(a.macro, separator="\t", has_header=False, new_columns=["macro", "member"])
        pairs = set(zip(m["macro"], m["member"]))
        rel = pairs | {(b, a) for a, b in pairs}
        lc = df.select("lang", "cld").unique()
        lc = lc.with_columns(rel=pl.struct("lang", "cld").map_elements(lambda r: (r["lang"], r["cld"]) in rel,
                                                                        return_dtype=pl.Boolean))
        df = df.join(lc, on=["lang", "cld"], how="left")
        same = same | pl.col("rel")
    df = df.with_columns(other=(pl.col("cld") != "") & ~same, miss=pl.col("label_script_share") < 0.2)
    per = df.group_by("label").agg(
        pages=pl.len(), median_score=pl.col("score").median(), low_score=(pl.col("score") < 0.5).mean(),
        script_miss=pl.col("miss").mean(), cld2_known=(pl.col("cld") != "").mean(),
        cld2_same=(same & (pl.col("cld") != "")).sum() / (pl.col("cld") != "").sum().clip(1),
        cld2_other=pl.col("other").mean(),
        other_hi=(pl.col("other") & (pl.col("score") >= 0.5)).sum()).with_columns(
        share=pl.col("pages") / total, suspicion=pl.col("script_miss") + pl.col("cld2_other"))
    known = set(df["cld"].unique().to_list())  # languages CLD2 outputs at all: only for these cld2_other is an error rate
    up = {b: a for a, b in pairs} if a.macro else {}
    per = per.with_columns(cld2_has_lang=pl.col("label").str.split("_").list.first().map_elements(
        lambda l: l in known or up.get(l) in known, return_dtype=pl.Boolean))
    pull = df.filter(pl.col("other")).group_by("label", "cld").len().join(per.select("label", "pages"), on="label") \
        .with_columns(of_label=pl.col("len") / pl.col("pages")).sort(["label", "len"], descending=[False, True])
    top = pull.group_by("label", maintain_order=True).agg(
        pulled=pl.concat_str([pl.col("cld"), pl.lit(":"), pl.col("len").cast(pl.Utf8)]).head(5).str.join(" "))
    per = per.join(top, on="label", how="left").filter(pl.col("pages") >= a.min_pages) \
        .sort(["suspicion", "pages"], descending=True)
    per.write_csv(a.out + ".tsv", separator="\t", float_precision=4)
    pull.write_csv(a.out + ".pull.tsv", separator="\t", float_precision=4)
    pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(60)
    print(f"{total} pages, {len(per)} labels with >= {a.min_pages} pages")
    cols = ["label", "pages", "median_score", "low_score", "script_miss", "cld2_other", "other_hi", "pulled"]
    print("by pages CLD2 calls another language at score >= 0.5 (survive a 0.5 threshold):")
    print(per.filter(~pl.col("label").str.starts_with("zxx_")).sort("other_hi", descending=True).select(cols).head(30))
    z = pl.col("label").str.starts_with("zxx_")
    print(per.filter(~z).select(cols).head(40))
    print(per.filter(z).select(cols))


if __name__ == "__main__":
    main()
