
# Smartglasses Speech Processing

## Goal
Build a reproducible classical multi-channel speech processing baseline for smartglasses.

The system should:
1. Suppress an interfering speaker while preserving the glasses wearer's speech.
2. Reduce spectral coloration introduced by the acoustic path.

## Current experiment
- No neural networks.
- Python implementation.
- Clean speech: LibriSpeech dev-clean.
- Acoustic impulse responses: Meta MCAS.
- Seven microphone channels.
- 20 pairs of speech recordings, each 4–6 seconds.
- Three input SNR conditions: -5, 0, +5 dB.
- Split original pairs into 6 calibration and 14 test pairs.

## Methods
1. Reference microphone baseline.
2. Delay-and-Sum beamforming with fractional delay compensation.
3. Delay-and-Sum followed by a fixed six-band equalizer.

EQ bands:
125–250, 250–500, 500–1000,
1000–2000, 2000–4000, 4000–8000 Hz.

Calibrate EQ only on calibration data.
Use median band corrections clipped to ±6 dB.

## References
- Owner speech convolved with reference microphone RIR.
- Original clean owner speech.

## Evaluation
- Use SI-SDR separately against each time-aligned reference.
- Report median per-pair improvements over the reference microphone for each input SNR.

## Coding requirements
- Use simple Python scripts and standard scientific libraries.
- Avoid unnecessary OOP and complex abstractions.
- Пиши короткие Python-скрипты с обычными функциями. Комментируй важные шаги по-русски.
- Explain important DSP operations and formulas.
- Use deterministic random seeds.
- Keep calibration and test data strictly separate.
- Never apply geometry delays twice if the measured RIRs already contain them.
- Write tests for fractional delays and channel alignment.
- Save configuration and metadata for reproducibility.
- Do not implement the whole pipeline at once.
- Complete and validate each step before moving on.

## Workflow
Start by inspecting the MCAS dataset structure,
sample rates, microphone order, RIR dimensions,
and source positions.

Do not assume the dataset's internal file structure
before inspecting actual files.
