"""
statistical analysis of the synthetic-log Turing-test results.

1. Matches each results file to the input set it scored.
2. Scores the LLM judge: accuracy with a 95% confidence interval, whether it
   beats a coin flip, how many fakes it caught (recall), how many real
   logs it accepted (specificity), and precision, F1, kappa and MCC.
3. Compares prompting strategies within each run: share of fakes caught
   per strategy, and an exact test of whether the strategies differ.
4. Compares paired conditions (V1 vs V2, and full vs stripped logs) with
   Fisher's exact test.
5. Checks how consistent the judge is when the same set was judged twice.
6. Measures how similar generated logs are to real ones, using the
   AttackLogGen metrics on masked logs.
7. Trains a simple classifier to tell real from fake logs, as in
   AttackLogGen Sec. 4.3.3, as a second judge.
8. Estimates how many logs each test needs (power analysis).
"""

import argparse
import csv
import glob
import itertools
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, permutation_test_score)
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

STRATEGIES = ["Zero-Shot", "Few-Shot", "Chain-of-Thought"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_input_sets(folder="inputs"):
    """{set_name: [(log, status, method), ...]} for every set in inputs/
    (full assessment sets and the 'Stripped' path-only sets)."""
    sets = {}
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        if not os.path.isfile(path):
            continue
        rows = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").rsplit("|", 2)
                if len(parts) == 3 and parts[0].strip():
                    rows.append((parts[0].strip(), parts[1].strip().upper(),
                                 parts[2].strip()))
        name = os.path.basename(path).replace(".txt", "").replace("_", " ")
        sets[name] = rows
    return sets


def parse_report(path):
    """Return matched predictions plus the number of missing predictions."""
    text = open(path, encoding="utf-8").read()
    detailed = text.split("DETAILED LOG RESULTS", 1)[1].split("MISSING PREDICTIONS", 1)[0]
    records = []
    for block in detailed.split("UUID: ")[1:]:
        fields = dict(re.findall(r"^(Log|True status|AI prediction|Generation method): (.*)$",
                                 block, re.M))
        if "Log" not in fields:
            continue
        records.append({
            "log": fields["Log"].strip(),
            "truth": fields["True status"].strip(),
            "pred": fields["AI prediction"].strip(),
            "method": fields["Generation method"].strip(),
        })
    missing = int(re.search(r"Missing predictions: (\d+)", text).group(1))
    total = int(re.search(r"Total logs in dataset: (\d+)", text).group(1))
    return records, missing, total


def identify_set(records, input_sets):
    """The input set whose FAKE lines match the report's FAKE lines best."""
    fakes = {r["log"] for r in records if r["truth"] == "FAKE"}
    best, best_score = None, -1
    for name, rows in input_sets.items():
        score = len(fakes & {r[0] for r in rows if r[1] == "FAKE"})
        if score > best_score:
            best, best_score = name, score
    return best, best_score, len(fakes)


# --------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------

def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def safe_div(a, b):
    return a / b if b else float("nan")


def confusion(records):
    tp = sum(r["truth"] == "FAKE" and r["pred"] == "FAKE" for r in records)
    fn = sum(r["truth"] == "FAKE" and r["pred"] == "REAL" for r in records)
    fp = sum(r["truth"] == "REAL" and r["pred"] == "FAKE" for r in records)
    tn = sum(r["truth"] == "REAL" and r["pred"] == "REAL" for r in records)
    return tp, fn, fp, tn


def judge_metrics(records):
    tp, fn, fp, tn = confusion(records)
    n = tp + fn + fp + tn
    acc = safe_div(tp + tn, n)
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)            # = detection rate of fakes
    spec = safe_div(tn, tn + fp)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    bal = (rec + spec) / 2
    po = acc
    pe = safe_div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    kappa = safe_div(po - pe, 1 - pe) if pe == pe and pe != 1 else float("nan")
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = safe_div(tp * tn - fp * fn, mcc_den)
    binom_p = stats.binomtest(tp + tn, n, 0.5).pvalue if n else float("nan")
    lo, hi = wilson(tp + tn, n)
    return dict(n=n, TP=tp, FN=fn, FP=fp, TN=tn, accuracy=acc, acc_ci_lo=lo,
                acc_ci_hi=hi, binom_p_vs_0_5=binom_p, precision=prec,
                recall_detection=rec, specificity=spec, f1_fake=f1,
                balanced_acc=bal, kappa=kappa, mcc=mcc,
                pred_fake_rate=safe_div(tp + fp, n))


def multivariate_hypergeom_pmf(cells, col_totals, row1_total, n_total):
    num = 1.0
    for a, c in zip(cells, col_totals):
        num *= math.comb(c, a)
    return num / math.comb(n_total, row1_total)


def freeman_halton_2xk(successes, totals):
    """Exact test for a 2 x k table (Fisher's exact test generalised)."""
    k_total = sum(successes)
    n_total = sum(totals)
    observed = multivariate_hypergeom_pmf(successes, totals, k_total, n_total)
    p = 0.0
    ranges = [range(0, t + 1) for t in totals]
    for cells in itertools.product(*ranges):
        if sum(cells) != k_total:
            continue
        prob = multivariate_hypergeom_pmf(cells, totals, k_total, n_total)
        if prob <= observed * (1 + 1e-9):
            p += prob
    return min(1.0, p)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def cohen_kappa_labels(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


# --------------------------------------------------------------------------
# Text processing for similarity + classifier tests
# --------------------------------------------------------------------------

MASKS = [
    (re.compile(r"^\[[^\]]*\d{2}:\d{2}:\d{2}[^\]]*\]"), "<TS>"),          # leading timestamp
    (re.compile(r"\[\w{3} \w{3} +\d+ [\d:]+ \d{4}\]"), "[<TS>]"),          # apache ts
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<IP>"),
    (re.compile(r"rhost=\S+"), "rhost=<HOST>"),
    (re.compile(r"\bport \d+"), "port <PORT>"),
    (re.compile(r"\[\d+\]"), "[<PID>]"),
    (re.compile(r"\buser=\S+"), "user=<USER>"),
    (re.compile(r"(for (?:invalid user |user )?)\S+( from)"), r"\1<USER>\2"),
    (re.compile(r"(Invalid user )\S+"), r"\1<USER>"),
    (re.compile(r"\b[0-9a-f]{16,}\b", re.I), "<HASH>"),
]


def mask(line):
    """Strong masking per AttackLogGen 4.3.3: timestamps, IPs, ports, PIDs,
    usernames, hashes. Hostnames in the syslog header are left in on purpose,
    so a hostname giveaway still shows up in the results."""
    for pattern, repl in MASKS:
        line = pattern.sub(repl, line)
    return line


def tokens(line):
    return re.findall(r"[A-Za-z_<>]+|\d+|[^\sA-Za-z\d]", line)


def avgmax_cosine(src, tgt, vec):
    if not src or not tgt:
        return float("nan")
    S, T = vec.transform(src), vec.transform(tgt)
    return float(cosine_similarity(S, T).max(axis=1).mean())


def js_divergence(a_lines, b_lines):
    ca = Counter(t for l in a_lines for t in tokens(l))
    cb = Counter(t for l in b_lines for t in tokens(l))
    vocab = sorted(set(ca) | set(cb))
    p = np.array([ca[t] for t in vocab], float)
    q = np.array([cb[t] for t in vocab], float)
    p /= p.sum()
    q /= q.sum()
    m = (p + q) / 2

    def kl(x, y):
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / y[nz])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)   # bits, bounded [0, 1]


def similarity_block(real, fake):
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2)).fit(real + fake)
    real_tok = [len(tokens(l)) for l in real]
    fake_tok = [len(tokens(l)) for l in fake]
    vr = {t for l in real for t in tokens(l)}
    vf = {t for l in fake for t in tokens(l)}
    return dict(
        n_fake=len(fake),
        tfidf_avgmax_gen_to_real=avgmax_cosine(fake, real, vec),
        tfidf_avgmax_real_to_gen=avgmax_cosine(real, fake, vec),
        js_divergence_bits=js_divergence(real, fake),
        tavg_real=np.mean(real_tok), tavg_gen=np.mean(fake_tok),
        tavg_dev_pct=abs(np.mean(fake_tok) - np.mean(real_tok)) / np.mean(real_tok) * 100,
        vocab_jaccard=len(vr & vf) / len(vr | vf),
        distinct_ratio_gen=len(set(fake)) / len(fake),
        distinct_ratio_real=len(set(real)) / len(real),
    )


def classifier_turing(real, fake, perms, seed=0):
    X = real + fake
    y = np.array([0] * len(real) + [1] * len(fake))
    out = {}
    models = {
        "logreg": LogisticRegression(max_iter=2000),
        "linsvm": LinearSVC(),
    }
    for name, clf in models.items():
        pipe = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), clf)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=seed)
        scores = cross_val_score(pipe, X, y, cv=rskf, scoring="accuracy")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        _, _, pval = permutation_test_score(pipe, X, y, cv=skf, n_permutations=perms,
                                            scoring="accuracy", random_state=seed)
        out[name] = (float(scores.mean()), float(scores.std()), float(pval))
    return out


# --------------------------------------------------------------------------
# Power analysis
# --------------------------------------------------------------------------

def n_one_sample_binomial(p1, p0=0.5, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return math.ceil(((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1)))
                      / (p1 - p0)) ** 2)


def n_two_proportions(p1, p2, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    return math.ceil(((za * math.sqrt(2 * pbar * (1 - pbar))
                       + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / (p1 - p2)) ** 2)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def f(x, d=3):
    if isinstance(x, float) and (math.isnan(x)):
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


PERM_FLOOR = [0.0]


def pfmt(p):
    if p != p:
        return "n/a"
    if PERM_FLOOR[0] and p <= PERM_FLOOR[0] + 1e-12:
        return f"<={PERM_FLOOR[0]:.3f} (floor)"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=500,
                    help="permutations for the classifier permutation test")
    ap.add_argument("--out", default="analysis_output")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    input_sets = load_input_sets()
    report_files = sorted(set(glob.glob("*esult*.txt") + glob.glob("*Rerun*.txt")))
    md = ["# Statistical analysis output", "",
          "Generated by `stats_analysis.py`. FAKE is the positive class throughout.", ""]

    # ---- 1. map reports to inputs -------------------------------------------
    runs = []
    for path in report_files:
        records, missing, total = parse_report(path)
        set_name, hit, nf = identify_set(records, input_sets)
        runs.append(dict(file=path, set=set_name, records=records, missing=missing,
                         total=total, match=f"{hit}/{nf}"))
    md += ["## 1. Which input set each report actually evaluated", "",
           md_table(["Report file", "Input set evaluated (matched by content)",
                     "FAKE lines matched", "Missing preds"],
                    [[r["file"], r["set"], r["match"], r["missing"]] for r in runs]),
           "", "Input sets with **no** evaluation report: " +
           (", ".join(s for s in input_sets if s not in {r['set'] for r in runs}) or "none"),
           ""]

    # ---- 2. judge metrics per run -------------------------------------------
    rows, csv_rows = [], []
    for r in runs:
        m = judge_metrics(r["records"])
        csv_rows.append(dict(file=r["file"], set=r["set"], **m))
        rows.append([r["file"], r["set"], m["n"],
                     f"{m['TP']}/{m['FN']}/{m['FP']}/{m['TN']}",
                     f"{f(m['accuracy'])} [{f(m['acc_ci_lo'])}, {f(m['acc_ci_hi'])}]",
                     pfmt(m["binom_p_vs_0_5"]), f(m["recall_detection"]),
                     f(m["specificity"]), f(m["precision"]), f(m["f1_fake"]),
                     f(m["balanced_acc"]), f(m["kappa"]), f(m["mcc"])])
    md += ["## 2. LLM-judge Turing test, per run", "",
           md_table(["Report", "Input set", "n", "TP/FN/FP/TN", "Accuracy [95% Wilson CI]",
                     "Binomial p (H0: acc=0.5)", "Recall (fakes caught)", "Specificity",
                     "Precision", "F1 (FAKE)", "Balanced acc", "Cohen's kappa", "MCC"], rows),
           ""]
    with open(os.path.join(args.out, "judge_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # ---- 3. strategy comparison within each run ------------------------------
    rows = []
    for r in runs:
        succ, tot, cells = [], [], []
        for s in STRATEGIES:
            recs = [x for x in r["records"] if x["method"] == s]
            k = sum(x["pred"] == "FAKE" for x in recs)
            lo, hi = wilson(k, len(recs))
            succ.append(k)
            tot.append(len(recs))
            cells.append(f"{k}/{len(recs)} [{f(lo, 2)}, {f(hi, 2)}]")
        p = freeman_halton_2xk(succ, tot)
        rows.append([r["file"], r["set"], *cells, pfmt(p)])
    md += ["## 3. Detection rate by prompting strategy (exact test across strategies)", "",
           md_table(["Report", "Input set", *[f"{s} caught [95% CI]" for s in STRATEGIES],
                     "Freeman-Halton exact p"], rows), ""]

    # ---- 4. V1 vs V2 prompt version ------------------------------------------
    rows = []
    by_set = defaultdict(list)
    for r in runs:
        by_set[r["set"]].append(r)
    pairs = []
    for s in sorted(by_set):
        if s.endswith("Assessment Logs") and s + " V2" in by_set:
            pairs.append(("V1 vs V2", s, s + " V2"))
        if s.startswith("Stripped "):
            full = s.replace("Stripped ", "") + " Assessment Logs V2"
            if full in by_set:
                pairs.append(("V2 full vs stripped", full, s))
    for label, a, b in pairs:
        r1, r2 = by_set[a][0], by_set[b][0]
        k1 = sum(x["truth"] == "FAKE" and x["pred"] == "FAKE" for x in r1["records"])
        n1 = sum(x["truth"] == "FAKE" for x in r1["records"])
        k2 = sum(x["truth"] == "FAKE" and x["pred"] == "FAKE" for x in r2["records"])
        n2 = sum(x["truth"] == "FAKE" for x in r2["records"])
        odds, p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
        rows.append([label, f"{a} -> {b}", f"{k1}/{n1}", f"{k2}/{n2}",
                     f"{k1/n1 - k2/n2:+.3f}", pfmt(p)])
    md += ["## 4. Paired conditions: fakes caught (Fisher's exact test)", "",
           "V1 vs V2 = prompt version. V2 full vs stripped = the same V2 fakes judged as full "
           "log lines vs request path / message only.", "",
           md_table(["Comparison", "Sets (A -> B)", "A caught", "B caught",
                     "Difference (A - B)", "Fisher exact p"], rows) if rows
           else "_No paired conditions evaluated yet._", ""]

    # ---- 5. run-to-run reliability -------------------------------------------
    rows = []
    for s, rs in sorted(by_set.items()):
        for a, b in itertools.combinations(rs, 2):
            pa = {x["log"]: x["pred"] for x in a["records"]}
            pb = {x["log"]: x["pred"] for x in b["records"]}
            common = sorted(set(pa) & set(pb))
            la, lb = [pa[c] for c in common], [pb[c] for c in common]
            agree = sum(x == y for x, y in zip(la, lb))
            bb = sum(x == "FAKE" and y == "REAL" for x, y in zip(la, lb))
            cc = sum(x == "REAL" and y == "FAKE" for x, y in zip(la, lb))
            rows.append([s, a["file"], b["file"], len(common),
                         f"{agree / len(common):.3f}",
                         f(cohen_kappa_labels(la, lb)), f"{bb}/{cc}",
                         pfmt(mcnemar_exact(bb, cc))])
    md += ["## 5. Run-to-run reliability (same input set judged twice)", "",
           md_table(["Input set", "Run A", "Run B", "Shared logs", "% agreement",
                     "Cohen's kappa (A vs B)", "Discordant (A=FAKE,B=REAL / reverse)",
                     "Exact McNemar p"], rows) if rows else "_No repeated runs._",
           "", "Note: Cohen's kappa is undefined (n/a) or misleading when one run "
           "predicts a single class for nearly every log. In that case report % agreement "
           "and the discordant counts.", ""]

    # ---- 6. similarity metrics -----------------------------------------------
    rows, csv_rows = [], []
    for s, data in input_sets.items():
        real = [mask(l) for l, st, _ in data if st == "REAL"]
        for strat in ["ALL"] + STRATEGIES:
            fake = [mask(l) for l, st, mth in data
                    if st == "FAKE" and (strat == "ALL" or mth == strat)]
            if not fake:
                continue
            sim = similarity_block(real, fake)
            csv_rows.append(dict(set=s, strategy=strat, **sim))
            rows.append([s, strat, sim["n_fake"], f(sim["tfidf_avgmax_gen_to_real"]),
                         f(sim["tfidf_avgmax_real_to_gen"]), f(sim["js_divergence_bits"]),
                         f"{sim['tavg_gen']:.1f} vs {sim['tavg_real']:.1f} "
                         f"({sim['tavg_dev_pct']:.0f}%)",
                         f(sim["vocab_jaccard"]), f(sim["distinct_ratio_gen"], 2)])
    md += ["## 6. Text similarity of generated vs real logs (masked)", "",
           md_table(["Input set", "Strategy", "n fake", "TF-IDF AvgMax gen->real",
                     "TF-IDF AvgMax real->gen", "JS divergence (bits, 0=identical)",
                     "Tokens/line gen vs real (dev.)", "Vocab Jaccard",
                     "Distinct-line ratio (gen)"], rows), ""]
    with open(os.path.join(args.out, "similarity_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # ---- 7. classifier-based Turing test -------------------------------------
    rows = []
    PERM_FLOOR[0] = 1 / (args.perms + 1)
    for s, data in input_sets.items():
        real = [mask(l) for l, st, _ in data if st == "REAL"]
        fake = [mask(l) for l, st, _ in data if st == "FAKE"]
        res = classifier_turing(real, fake, args.perms)
        rows.append([s, len(real) + len(fake),
                     f"{res['logreg'][0]:.3f} ± {res['logreg'][1]:.3f}", pfmt(res["logreg"][2]),
                     f"{res['linsvm'][0]:.3f} ± {res['linsvm'][1]:.3f}", pfmt(res["linsvm"][2])])
    md += ["## 7. Classifier-based Turing test (AttackLogGen Sec. 4.3.3 protocol)", "",
           "Character 3-5-gram TF-IDF on masked lines; accuracy is mean ± SD over 10x "
           "repeated stratified 5-fold CV. p is a permutation test (labels shuffled "
           f"{args.perms}x): small p = the classifier separates real from fake better "
           "than chance.", "",
           md_table(["Input set", "n", "LogReg acc", "LogReg perm. p", "Linear SVM acc",
                     "SVM perm. p"], rows), ""]
    PERM_FLOOR[0] = 0.0

    # ---- 8. power -------------------------------------------------------------
    rows = [[f"Judge accuracy 0.50 vs {p1:.2f}", n_one_sample_binomial(p1)]
            for p1 in (0.6, 0.65, 0.7, 0.8)]
    rows += [[f"Strategy A detects {a:.0%} vs B {b:.0%} (per strategy)", n_two_proportions(a, b)]
             for a, b in ((0.3, 0.7), (0.2, 0.6), (0.5, 0.8))]
    lo, hi = wilson(21, 42)
    lo7, hi7 = wilson(3, 7)
    md += ["## 8. Power / sample size (alpha = 0.05, power = 0.80)", "",
           md_table(["Comparison", "Logs needed"], rows), "",
           f"Current precision: with n = 42 an observed accuracy of 0.50 has 95% CI "
           f"[{lo:.2f}, {hi:.2f}]. With n = 7 per strategy, 3/7 caught has CI "
           f"[{lo7:.2f}, {hi7:.2f}].", ""]

    report = "\n".join(md)
    with open(os.path.join(args.out, "stats_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)


if __name__ == "__main__":
    main()
