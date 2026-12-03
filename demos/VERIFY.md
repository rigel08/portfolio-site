# Do the browser demos give the same answers as Python?

Each in-browser demo was checked against the project's own Python code on at least three examples.
Checks ran on 2026-12-03 (Before the Labels: 2026-12-04) in Chromium (the Claude desktop browser pane), ONNX Runtime Web 1.31.1, WebAssembly
backend, one thread, with the pages served from a local static server. Each page has a
`window.__demo.parity()` hook that runs the comparison below. Python references are in `demos/parity/`;
export and check scripts are in `demos/tools/`.

**Pass rule.** Full-precision models: largest probability difference ≤ 1e-3. Compressed models: the same
decision on every example, and the difference explained by compression rather than the runtime. The
runtime part is measured separately, as browser against Python ONNX Runtime on the same file.

| Demo | Model in the browser | Examples | Browser vs PyTorch (the project's code) | Result |
|---|---|---|---|---|
| Twelve to One (ECG) | 3 × ResNet1d, fp32, 1.7 MB each | 6 records × 3 lead settings = 18 | max \|Δp\| **1.8e-7** over 90 class probabilities; 1D Grad-CAM max \|Δ\| 5.3e-6 (3 maps) | Pass |
| PolypShift | ResNet34 U-Net, fp16 weights / fp32 compute, 49 MB | 3 images, 4-flip TTA | max \|Δp\| per pixel **3.4e-4, 3.2e-4, 5.4e-4** against the original fp32 ONNX; mask Dice at 0.4: 1.0000, 1.0000, 0.99997 | Pass |
| ShortcutCheck | ResNet18, fp16 weights / fp32 compute, 22 MB | 4 X-rays × (original, border greyed, centre greyed) | max \|Δp\| **2.5e-4** over 12 scores; Grad-CAM max \|Δ\| 0.004; all 12 decisions the same | Pass |
| SecondSite | 5 × ResNet18 in one graph, int8 weights / fp32 compute, 56 MB | 12 (the Python demo's seeded draw) | flag 12/12 and referral 12/12 the same; max \|Δp\| 0.022, entropy 0.026, new-source score 6.2% (relative), outside-lung share 0.008 | Pass (compressed) |
| Before the Labels (ECG encoder) | SimCLR encoder, fp32, 1.6 MB | all 336 library ECGs × (12 leads, Lead I) = 672 | embedding cosine ≥ **0.99999999999999**, max \|Δ\| 5.7e-6 over 256 numbers; same top-5 statistic as Python (1.84 / 1.74) | Pass |
| Worried Doctors | none: replay of saved LightGBM outputs | all 40 stays, 1954 hours | replayed risk vs `samples.parquet`: max \|Δ\| 5.0e-6 (rounding); alarms at the frozen threshold identical in all 1954 hours | Pass (replay) |

## Details

### Twelve to One (ECG)
`.pt` checkpoints exported with `torch.onnx.export` (opset 17) with two outputs, logits and the last feature
map. The browser repeats the evaluation protocol: per-lead standardisation, seven overlapping 2.5 s windows,
logits averaged, divided by the saved temperature, sigmoid. Example ECGs are stored rounded to 1e-4 mV, and
the PyTorch reference used the same rounded input. Grad-CAM: the head (concat mean/max pool → BN → Linear →
ReLU → BN → Linear) has a closed-form gradient, so the browser computes it from the feature map and the head
weights. It matched autograd Grad-CAM (`ecg_gradcam_pytorch.json`) to 5e-6. The repo's Gradio app shows
integrated gradients instead, which needs autograd and is not ported.

### PolypShift
The original `model.onnx` (98 MB) was rewritten with every large weight stored as fp16 plus a `Cast` to
fp32 (`tools/compress_onnx.py`). Python, 20 Kvasir test images: fp16 max |Δp| 0.001, mask Dice vs fp32
≥ 0.9999. An int8 version (25 MB) moved probabilities by up to 0.097 (Dice ≥ 0.988), so it was rejected.

| Example | Browser vs Python ORT, same fp16 file | Browser vs original fp32 | Mask Dice vs fp32 |
|---|---|---|---|
| example_1 | 8.0e-6 | 3.4e-4 | 1.0000 |
| example_2 | 7.7e-6 | 3.2e-4 | 1.0000 |
| example_3 | 8.0e-6 | 5.4e-4 | 0.99997 |

These rows feed the browser exactly the 256 × 256 pixels that OpenCV produced (`parity/polyp/*_256.png`).
In normal use the browser resizes with the canvas instead of OpenCV's `INTER_AREA`. That changes
single pixels by up to 0.15 in probability, but mask Dice against the Python pipeline stays at 0.9994,
0.9976 and 0.9986.

### ShortcutCheck
ResNet18 exported with outputs `logit` and `layer4`. The shipped checkpoint already stores 16-bit weights,
so fp16 storage loses nothing. Grad-CAM uses the closed form for global-average-pool + one linear output:
relu(Σ w_c A_c / 49), then bilinear upsampling with `align_corners=False` and min-max scaling, as in
`src/gradcam.py`. "Grey" sets the normalised tensor to 0 on the masked pixels, as in `src/shortcut.py`.

| Example | Original (browser / PyTorch) | Border greyed | Centre greyed |
|---|---|---|---|
| pneumonia_caught_test102 | 1.0000 / 1.0000 | 0.99915 / 0.99915 | 0.98319 / 0.98316 |
| pneumonia_MISSED_test88 | 0.04340 / 0.04364 | 0.98818 / 0.98820 | 0.43655 / 0.43648 |
| normal_cleared_test222 | 9.2e-10 / 9.2e-10 | 0.00813 / 0.00820 | 0.20195 / 0.20170 |
| normal_FALSE_ALARM_test9 | 0.99988 / 0.99988 | 0.99899 / 0.99899 | 0.82921 / 0.82909 |

The flag threshold is 0.922, so every decision is the same in the browser.

### SecondSite
The five ensemble members were combined into one ONNX graph. Its outputs are the member logits, the baseline
member's 512-d features (for the Mahalanobis new-source score) and the five final feature maps (for Grad-CAM).
fp32 would be 224 MB and fp16 112 MB, so the weights are stored as per-output-channel int8 with
`DequantizeLinear` (56 MB); arithmetic stays fp32.

- **Quantisation, Python, 300 random test images per source:** AUC fp32 → int8 internal 0.9891 → 0.9897,
  external 0.6911 → 0.6910. Pneumonia-flag agreement 99.7% / 99.3%. Uncertainty-referral agreement 100% / 100%.
  Max |Δp| 0.033 / 0.045.
- **Runtime, browser vs Python ORT on the same int8 file, 12 examples:** max |Δp| 3.5e-7, entropy 8e-7,
  new-source score 1.5e-6 (relative).
- **End to end, browser vs PyTorch fp32, 12 examples:** all flags and referrals the same (table above). The
  new-source score differs by up to 6%. In these examples it is far from the cut-off (1067), but an image close
  to the cut-off could fall on the other side of it in the browser.

The attention check needs a lung mask from a separate segmenter. The demo ships the precomputed, widened
masks for the 12 examples and reports "not run" for uploads.

### Before the Labels (ECG encoder)
`encoder.onnx` and `config.json` are the files published at
[rigel08/before-the-labels-ecg-encoder](https://huggingface.co/rigel08/before-the-labels-ecg-encoder). `tools/btl_export.py`
picks the library (PTB-XL test fold 10, records with exactly one superclass, up to 70 per class with seed 0: 70 NORM,
70 MI, 70 STTC, 70 CD and all 56 HYP), stores the signals as int16 microvolts, and computes every library embedding
in PyTorch (`checkpoints/ssl_encoder.pt`, CPU) from those int16 signals. The browser follows the model card's
protocol: per-lead normalisation, Lead I mode sets the other 11 leads to 0 after normalising, 7 overlapping
2.5 s windows, embeddings averaged. The parity hook embeds all 336 ECGs live in both lead settings and compares them
with the shipped PyTorch embeddings (`parity/before_the_labels_browser.json`): lowest cosine 0.99999999999999,
largest single difference 5.7e-6. Python ONNX Runtime vs PyTorch on 10 ECGs (`tools/btl_ort_check.py`): lowest
cosine 0.99999994. One query (ecg 19305, Lead I) was also re-ranked in numpy from the shipped files and gave the
same 5 neighbours and similarities as the page. The map is a t-SNE of all 2,158 fold-10 embeddings, computed
offline (perplexity 40, seed 0); it is a picture, not a measurement.

### Worried Doctors (replay)
No model runs in the browser. LightGBM needs about a hundred engineered features per hour, and the repo
does not ship them for the demo stays, so porting the feature pipeline to JavaScript was out of scope. The page replays
`demo/samples.parquet` from the published `main` branch: risk scores and SHAP drivers computed in Python by
the project's model. The threshold slider is a what-if on those saved scores. The page labels this as a
replay in its header and on the demos index.

## Reproduce
```bash
# ECG export + references (any venv with torch + onnx)
python demos/tools/ecg_export.py && python demos/tools/ecg_ref.py
# Before the Labels library, embeddings, map (ecg-foundation-model venv: torch + sklearn)
python demos/tools/btl_export.py && python demos/tools/btl_ort_check.py
# weight compression
python demos/tools/compress_onnx.py model.onnx out.onnx fp16   # or int8
```
Then serve the site (`python3 -m http.server`), open a demo, and run
`await window.__demo.parity()` in the browser console.
