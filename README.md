# vevo_flow

Automated blood **velocity**, vessel **diameter**, and volumetric **flow** from
VisualSonics Vevo ultrasound exports. Reimplements the FloWave.US pipeline
(Coolbaugh et al., *J Appl Physiol* 121(4):849–857, 2016) and adapts it from
screen-capture AVI to Vevo's native per-frame export.

```
Q(t) = TAMean(t) · π · (D(t)/2)² · 60      [mL/min]
shear(t) = 4 · TAMean(t) / D(t)            [1/s]
```

## Why this differs from FloWave.US

FloWave.US analyses video filmed off a monitor. This data set is a Vevo raw
export (B-mode, spectral Doppler, color Doppler, ECG, and a rendered composite
PNG per frame, plus `.vxml` parameter sidecars). Two consequences:

| | FloWave.US (AVI) | vevo_flow (Vevo export) |
|---|---|---|
| Pixel scaling | hand-written `UsSetup.m` per scanner | read from `.vxml` (`vxml.py`) |
| Cardiac gating | peak-pick velocity w/ operator threshold | **R-wave gated off the ECG strip** (`ecg.py`) |
| Subpixel floor | limited by screen capture | raw layers avoid it (`raw.py`, once decoded) |
| Overlay text | burned into pixels | color separated per channel (`imageio.py`) |

The ECG gating is the main upgrade: every composite frame carries a
physiological ECG, so beats are segmented on the R-wave instead of the velocity
shape.

## Honest limitations of this data set

- **Color Doppler is painted over the lumen and near wall in every acquisition.**
  Diameter is the dominant error term (it enters flow squared), and this
  protocol compromises it. `diameter.py` masks color before wall tracking;
  `bmode.py` provides a fallback single value from a clean color-off B-mode
  clip, which is the trustworthy source when one exists.
- **~0.75 s per acquisition (4–5 beats), discrete captures.** Suitable for
  per-acquisition summary statistics, not a continuous 90-second flow response
  curve.
- **Mouse heart rate ~400 bpm.** `ecg.py` and `beats.py` use short refractory
  windows accordingly; beat-shape features are coarse at this sampling.
- **Raw binary layouts (`.bimg/.dimg/.pimg`) are undocumented.** `raw.py`
  probes and factors geometry against the `.vxml`, but the byte layout must be
  pinned against a known frame before those layers can be trusted. Until then
  the pipeline runs on the composite PNG.

## Layout

```
vevo_flow/
  vxml.py       parse .vxml -> pixel scaling (defensive keyword matching)
  panels.py     locate B-mode / spectrum / ECG panels in the composite PNG
  imageio.py    load + color-Doppler separation
  spectrum.py   intensity-weighted TAMean + TAMAX envelope per column
  stitch.py     reassemble sweeping frames by xcorr overlap
  ecg.py        ECG trace recovery + Pan-Tompkins R-peak detection
  filters.py    Savitzky-Golay (FloWave 3rd-order/11-pt), MAD, smoothing
  diameter.py   color-masked wall gradients + DP continuity + subpixel
  bmode.py      fallback diameter from a clean B-mode clip
  beats.py      ECG-gated (or velocity-peak) beat segmentation + features
  flow.py       per-beat flow, shear rate, weighted mean flow
  pipeline.py   end-to-end per-acquisition and per-study
  plotting.py   FloWave panel-5-style summary figures
  cli.py        analyze / frame / probe subcommands
  raw.py        Vevo .bimg/.dimg/.pimg probe + geometry solver
```

## Usage

```bash
pip install -e .

# one composite frame
python -m vevo_flow.cli frame data/PWV/.../20260609133520076.png \
    --vxml data/PWV/.../20260609133520076.vxml --plot out.summary.png

# a whole study -> per-beat CSV
python -m vevo_flow.cli analyze data/PWV -o beats.csv

# probe a raw layer's geometry
python -m vevo_flow.cli probe data/PWV/.../20260609133520076.dimg \
    --vxml data/PWV/.../20260609133520076.vxml
```

## Validation plan

Reproduce the FloWave.US validation design before trusting any number:

1. **Flow phantom** — latex tubing (known ID) in a tissue-mimicking gel,
   peristaltic pump, collected volume weighed as gold standard.
2. **Intra/inter-observer** vs manual Vevo LAB tracing.
3. Report **Bland–Altman** bias + limits of agreement and **ICC**, not r².

Note: the `.mxml` measurement sidecars in this export are 167 bytes (empty), so
no operator ground truth ships with the data — Vevo LAB tracings must be
generated separately for step 2.

## Tests

```bash
pytest            # numeric core: filters, DP tracking, flow formulae, geometry
```

Tests cover the deterministic math on constructed arrays; image-stage tests
require sample frames, which are not redistributed here.
