# Rare Word Pulse

**Joseph Chames** · Language model learning · One controlled training run

**Does seeing a rare word once help a model tell where it belongs?**

I introduced 200 rare words once each during continued training of a 98M-parameter BabyLM model. Another 200 matched words served as controls. Scores rose in sentences where a word fit and almost as much in sentences where it did not.

The estimated difference was **+0.021 nats** with a 95% interval from **−0.068 to +0.106**. The interval includes zero. The experiment did not meet the preselected condition for a longer forgetting test, so I stopped before that run.

[Read the three-page case study](Rare_Word_Pulse_Case_Study.pdf) · [Check the numbers](#run-the-analysis-yourself) · [See the protocol](protocol.json)

![Word-score changes after a single exposure](rare_word_linkedin.png)

## The result

These are changes relative to the matched controls, averaged over updates 10–50 after exposure. The score is the target word’s log probability, measured in nats.

| Test context | Score change | 95% interval |
|---|---:|---:|
| Appropriate context | +0.332 | [+0.226, +0.436] |
| Mismatched context | +0.312 | [+0.209, +0.415] |
| Difference between the two | +0.021 | [−0.068, +0.106] |

The contrast uses paired observations before rounding. Subtracting the two rounded entries can therefore differ by 0.001. The interval describes uncertainty across word pairs in this run. It leaves both positive and negative effects plausible.

The [full figure](rare_word_learning_curves.png) also includes scores from the exposure excerpts. The [short report](Rare_Word_Pulse_Case_Study.pdf) covers the design and additional checks.

## What changed before the run

Review caught markup and spaced punctuation in 329 of the 400 candidate excerpts. Those patterns were cleaned without changing the selected words or their assignments.

An early comparison also mixed word frequency with tokenizer length. That threshold was replaced before exposure. Splitting the experiment into stages meant I could check the initial learning signal before committing to the longer run.

## Run the analysis yourself

Use Python 3.11 or later. With NumPy installed, `python reproduce.py --check` verifies the saved analysis directly against [the raw scores](raw_scores.npz) without creating files or importing a plotting library. The output includes the number of values compared, the largest absolute difference and the original stopping decision.

For the full tables and plots, use a fresh environment and run the following commands.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python make_linkedin_figure.py
```

The first script rebuilds the statistics from `raw_scores.npz`, checks them against `analysis.json`, and saves the detailed figure and tables in `figures/`. The second plots the same two curves and intervals as the overview above using Matplotlib. Typography and spacing may differ.

After installing dependencies, this takes seconds on CPU. No model download or GPU is needed. It reproduces the saved experiment’s analysis, not its training run. The frozen settings are in [protocol.json](protocol.json), and [provenance.json](provenance.json) records the source revisions and hashes.

## Limits

There was one completed run at a low learning rate (`5e-5`), with one exposure per treated word. A higher-rate branch stopped at a development-loss check before any exposure. Repeated exposures or another stable setting could produce a different result.

The intervals resample word pairs, not independent training runs. Most words had only one distinct appropriate context. Absence was checked in the continuation text, not across all of the model’s earlier training. Long-term forgetting was never tested.

The successful run took 7.1 minutes, estimated at 0.795 Colab units. That excludes the earlier profile, setup, idle time and the rest of the research project.

## File integrity

[SHA256SUMS.json](SHA256SUMS.json) covers the files in this revision. The [original checksum list](https://github.com/Hc1012/Rare-Word-Pulse/blob/0771c62a36310f77f603cbe18a2dcc6eb283bb2f/SHA256SUMS.json) records the earlier release. The raw scores, protocol, saved analysis and original verification record are unchanged.

## Sources

The project used AI assistance for code, analysis and design review.

- [BabyLM public GPT-2 strict-small model](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict-Small).
- [Algayres et al. (2025), LongTail-Swap](https://aclanthology.org/2025.findings-emnlp.601/) and its [official code](https://github.com/facebookresearch/lt-swap).
- [Chang and Bergen (2022), Word Acquisition in Neural Language Models](https://aclanthology.org/2022.tacl-1.1/).
- [Chang, Tu and Bergen (2024), Characterizing Learning Curves During Language Model Pre-Training](https://aclanthology.org/2024.tacl-1.74/).

The repository contains numerical scores and analysis code. It does not redistribute model weights, training text or test sentences.
