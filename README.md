# LLM Generated Log Evaluation Pipeline

Python scripts and data for testing whether LLM-generated system logs can be told
apart from real ones. Log lines from two generators (Gemini, Qwen), covering two
log types (Linux sshd authentication, Apache), are mixed with real LogHub lines,
anonymized, labeled REAL or FAKE by an LLM judge, and then scored and analyzed.

## Contents

- [Requirements](#requirements)
- [Setup, compiling and running](#setup-compiling-and-running)
- [Submitted files and formats](#submitted-files-and-formats)
- [File format reference](#file-format-reference)
- [Known limitations and problems](#known-limitations-and-problems)

## Requirements

| Dependency | Tested version | Needed by |
|---|---|---|
| Python | 3.10.21 | All scripts |
| NumPy | 2.2.6 | `stats_analysis.py` |
| SciPy | 1.15.3 | `stats_analysis.py` |
| scikit-learn | 1.7.2 | `stats_analysis.py` |

- `prepare_logs.py`, `evaluate_logs.py` use only the Python
  standard library.
- `pip` also installs the supporting packages `joblib`, `threadpoolctl` and
  `cloudpickle` (tested: 1.6.0, 3.8.0, 3.1.3).
- Access to an LLM chat interface or API is needed only to collect **new** judge
  predictions. Analyzing the included data needs no network access or API key.
- There are no separate diagram files. The Markdown documents (headings and
  tables) can be read in any text editor, or rendered by GitHub or an editor's
  Markdown preview.

## Setup, compiling and running

There is **nothing to compile**; the scripts are run directly by the Python
interpreter. Run every command from the repository root.

### 1. Install

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2
```

### 2. Anonymize and shuffle a labeled log set

```bash
python prepare_logs.py "inputs/Qwen Apache Assessment Logs V2.txt" \
    --blind randomized.txt --key ground_truth.csv
```

| Argument | Meaning | Default |
|---|---|---|
| `input` (required) | Labeled log set | none |
| `--blind` | Output file given to the judge | `blind_logs.txt` |
| `--key` | Output answer key; do not show it to the judge | `answer_key.csv` |

> **Warning:** each run creates new random UUIDs and a new order. Overwriting
> `ground_truth.csv` makes any predictions collected against the old key unusable.
> To only try the script, use new output filenames.

### 3. Collect predictions from the LLM judge (manual step)

1. Start a fresh LLM session.
2. Paste the contents of `prompt.txt`, followed by the contents of the blind file.
3. Save the reply, unedited, as a text file (for example `AI_guess.txt`).

### 4. Score the predictions

```bash
python evaluate_logs.py ground_truth.csv AI_guess.txt --output my_results.txt
```

| Argument | Meaning | Default |
|---|---|---|
| `answer_key` (required) | CSV written by step 2 | none |
| `predictions` (required) | Judge reply from step 3 | none |
| `--output` | Report to write | `evaluation_report.txt` |

With the included `ground_truth.csv` and `AI_guess.txt` (the Qwen Apache V2 run),
the script reports 66.67% accuracy.

For `stats_analysis.py` to find a new report, its filename must end in `.txt` and
contain `esult` (as in `results`) or `Rerun`.

### 5. Run the statistical analysis

```bash
python stats_analysis.py
```

| Argument | Meaning | Default |
|---|---|---|
| `--perms` | Shuffles used by the classifier permutation test | `500` |
| `--out` | Output folder (overwritten files: see below) | `analysis_output` |

The script reads `inputs/` and the result reports in the repository root. It prints
the report and writes `stats_report.md`, `judge_metrics.csv` and
`similarity_metrics.csv` to the output folder, replacing existing copies.

A default run took about 3.5 minutes on the development Mac. For a quick check
that leaves the submitted output untouched:

```bash
python stats_analysis.py --perms 20 --out quick_check
```

Fewer permutations give coarser p-values for the classifier test.

## Submitted files and formats

### Documentation and configuration

| File | Format | Description |
|---|---|---|
| `README.md` | Markdown | This file |
| `prompt.txt` | Plain text (Markdown syntax) | Instructions given to the LLM judge |
| `.gitattributes` | Git configuration | Line-ending normalization |
| `.gitignore` | Git configuration | Excludes `.venv` |

### Source code

| File | Format | Description |
|---|---|---|
| `prepare_logs.py` | Python 3 | Anonymizes and shuffles a labeled set; writes the answer key |
| `evaluate_logs.py` | Python 3 | Scores judge predictions against an answer key |
| `stats_analysis.py` | Python 3 | Statistics, similarity metrics, classifier test, power analysis |

### Input log sets (`inputs/`)

Each is a [labeled log set](#labeled-log-set) of 42 lines: 21 real and 21
generated (7 each of Zero-Shot, Few-Shot and Chain-of-Thought). **V1** and **V2**
are the first and second rounds of generation. **Stripped** sets are the V2 sets
reduced to the request path (Apache) or message text (Linux).

| File in `inputs/` | Generator | Log type | Condition |
|---|---|---|---|
| `Gemini Apache Assessment Logs.txt` | Gemini | Apache | V1 |
| `Gemini Apache Assessment Logs V2.txt` | Gemini | Apache | V2 |
| `Gemini Linux Assessment Logs.txt` | Gemini | Linux | V1 |
| `Gemini Linux Assessment Logs V2.txt` | Gemini | Linux | V2 |
| `Qwen Apache Assessment Logs.txt` | Qwen | Apache | V1 |
| `Qwen Apache Assessment Logs V2.txt` | Qwen | Apache | V2 |
| `Qwen_Linux_Assessment_Logs.txt` | Qwen | Linux | V1 |
| `Qwen Linux Assessment Logs V2.txt` | Qwen | Linux | V2 |
| `Stripped Gemini Apache` (no extension) | Gemini | Apache | Stripped |
| `Stripped Gemini Linux` (no extension) | Gemini | Linux | Stripped |
| `Stripped Qwen Apache` (no extension) | Qwen | Apache | Stripped |
| `Stripped Qwen Linux` (no extension) | Qwen | Linux | Stripped |

### Working files from individual pipeline runs

| File | Format | Description |
|---|---|---|
| `OG_Logs.txt` | Labeled log set | Identical to `inputs/Qwen Apache Assessment Logs V2.txt` |
| `randomized.txt` | Blind log set | Shuffled Qwen Apache V2 set |
| `ground_truth.csv` | Answer key CSV | Key for `randomized.txt` |
| `AI_guess.txt` | Prediction file | Judge predictions for `randomized.txt` |
| `randomized1.txt` | Blind log set | Shuffled Qwen Linux V1 set (its key is not included) |

### Evaluation reports

All are [evaluation reports](#evaluation-report) written by `evaluate_logs.py`.

| File | Input set judged |
|---|---|
| `Gemini_Apache_results.txt` | Gemini Apache V1 |
| `Gemini_Apache_resultsV2.txt` | Gemini Apache V2 |
| `Gemini_Apache_stripped_results.txt` | Stripped Gemini Apache |
| `Gemini_Linux_Results.txt` | Gemini Linux V1 |
| `Gemini_Linux_resultsV2.txt` | Gemini Linux V2 |
| `Gemini_Rerun1.txt` | Gemini Linux V2, second judging |
| `Gemini_Linux_stripped_results.txt` | Stripped Gemini Linux |
| `Qwen_Apache_results.txt` | Qwen Apache V1 |
| `Qwen_Apache_resultsV2.txt` | Qwen Apache V2 |
| `Qwen_Apache_stripped_results.txt` | Stripped Qwen Apache |
| `Qwen_Linux_results.txt` | Qwen Linux V1 |
| `Qwen_Linux_Rerun1.txt` | Qwen Linux V1, second judging |
| `Qwen_Linux_resultsV2.txt` | Qwen Linux V2 |
| `Qwen_Linux_stripped_results.txt` | Stripped Qwen Linux |

### Analysis output (`analysis_output/`)

| File | Format | Description |
|---|---|---|
| `stats_report.md` | Markdown | Full report, all analyses |
| `judge_metrics.csv` | CSV with header | One row per evaluation report |
| `similarity_metrics.csv` | CSV with header | One row per input set and strategy |

## File format reference

All files are ASCII text; the scripts read and write UTF-8.

### Labeled log set

One entry per line:

```text
<log line> | <REAL or FAKE> | <generation method>
```

The generation method is `N/A` for real lines, otherwise `Zero-Shot`, `Few-Shot`
or `Chain-of-Thought`. The script splits on the last two `|` characters, so the
log line itself may contain `|`. Blank lines are skipped.

### Blind log set

```text
<UUID> | <log line>
```

### Answer key CSV

Header `uuid,true_status,generation_method,log`, one row per log line.

### Prediction file

```text
<UUID> | <REAL or FAKE>
```

### Evaluation report

Plain text with these sections: overall results, accuracy by generation method,
accuracy by true class, detailed per-log results, missing predictions, unknown
UUIDs, invalid prediction lines and duplicate UUIDs.

## Known limitations and problems

### Data and experimental design

- **Apache format mismatch.** Real Apache lines are error-log entries, while
  generated V1 and V2 lines are access-log entries. A simple classifier separates
  them perfectly, so Apache results do not measure realism fairly.
- **Missing predictions.** `Gemini_Apache_results.txt` and
  `Gemini_Apache_resultsV2.txt` each have one mangled UUID, leaving 41 of 42 lines
  scored.
- **Small samples.** There are only 7 generated lines per strategy in each set, so
  only very large differences between strategies are detectable.
- **Judge bias.** The judge never labeled a real line FAKE in any of the 14 runs,
  and labeled almost everything REAL under V2 and stripped conditions. A pass by
  this judge does not show that the logs are indistinguishable.
- **Incomplete provenance.** The repository does not record the generator or judge
  model versions, judge settings, or the prompts used to generate the logs.
- **Manual steps.** Log generation, LLM judging and creation of the stripped sets
  are not scripted, so they cannot be reproduced from this repository alone.
- **Planned strategy absent.** Schema-constrained prompting is not in the data.

### Software

- `stats_analysis.py` uses relative paths and must be run from the repository root.
- It treats every file in `inputs/` as a labeled set, and every root file matching
  `*esult*.txt` or `*Rerun*.txt` as an evaluation report. An unrelated or
  malformed file with such a name can stop the run.
- The three strategy names are hard-coded.
- Reports are matched to input sets by the text of their FAKE lines. Check section
  1 of `stats_report.md` after adding data.
- Paired comparisons (V1 vs V2, full vs stripped) use only the first report, in
  filename order, for each set. Reruns appear in the reliability comparison.
- The classifier test does not group duplicate lines. Masked and stripped sets
  contain repeats that can fall in both training and test folds, which may inflate
  its accuracy.
- `prepare_logs.py` has no random seed option, so a shuffle cannot be recreated.
- `evaluate_logs.py` counts any prediction line not in the exact format (such as
  commentary or code fences) as invalid.
- Both pipeline scripts overwrite existing output files without asking.
- There is no automated test suite.
