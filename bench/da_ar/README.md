# Danish and Arabic CTC pilot

A reproducible experiment for discussion before adding language support. No application code, shipped parameters or default scores change. The scripts use the existing linear output adapter and frozen ZIPA q4 backbone. They do not train a LoRA or a learner calibration model.

## Run on Linux

From the repository root in a clean Python 3.12 virtual environment, install eSpeak NG 1.51 with Danish and Arabic data (libespeak-ng.so.1), curl and then run

```sh
python -m pip install -e . numpy==1.26.4 soundfile==0.14.0 torch==2.8.0 mishkal==0.4.1 huggingface_hub
python bench/da_ar/smoke.py
bash bench/da_ar/run.sh
```

Allow several GB of disk space. The initial run fetches both FLEURS archives and the Pronunciada model. Use a clean working directory if changing the audio, backbone or precision. The cached posteriors are keyed by audio stem only. Each language directory gets candidate.npz, training.json and results.json. Repeating the experiment can give small differences across runtime versions. Only summary statistics and code are committed.

## Data and labels

[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd), Conneau et al., [2022](https://arxiv.org/abs/2205.12446), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Deterministic subsets of da_dk and ar_eg, original train/dev/test boundaries, normalized text and mono 16 kHz PCM conversion. Each language has 1,200 training examples, 160 development examples and 200 test examples. One Arabic training target could not fit the CTC frame count. The scripts check digests, exact text separation across splits and duplicate audio. Speaker IDs are unavailable. Danish evaluation recordings are labeled male and Arabic evaluation recordings female. These results cannot establish performance for other populations.

Danish uses eSpeak NG with two IPA character normalizations. Arabic uses Mishkal to supply missing vowel marks on sparsely vocalized text, removes a trailing case mark, then uses eSpeak NG. Both pass through the generic IPA front end. These are noisy targets. They need linguistic review, especially stød, reduced vowels, emphatics, geminates and pause forms. This is ordinary read speech. No Qur’anic recordings are included.

## Evaluation

See [the predefined protocol](protocol.md). One ten-epoch CPU run per language, batch size 16, seed 0. Development CTC selects the checkpoint. Results are token-weighted negative log likelihood and a reference-choice diagnostic, averaged over 200 test prompts per language. We change one deterministic consonant token in each **reference**, keeping the waveform fixed. A tie gets half credit. Intervals are percentile bootstrap intervals over prompts, with 3,000 paired resamples. Without speaker metadata these intervals do not account for repeated voices.

| Locale | CTC/token before → after | Reference preferred before → after | Difference, 95% interval |
|---|---|---|---|
| da_dk | 3.763 → 1.806 | 69% → 93% | +24 points [18.5, 30.5] |
| ar_eg | 2.935 → 1.552 | 87.5% → 97% | +9.5 points [6, 14] |

The substitution pool deliberately stays simple. Some substitutions are implausible in the language, so phonotactic and target-frequency effects can raise preference even when an acoustic cue is weak. This does not test learner mistakes, naturalness or teacher agreement. The dev quantiles are descriptive only. The eligible flag applies to experimental use only. Production support needs native-reviewed inventories, human-rated errors, independent calibration and evaluation across speakers and accents.
