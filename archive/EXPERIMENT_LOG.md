# Imagenette reproduction log

This is an independent reproduction of arXiv:2509.21209. Settings omitted by
the conformal-explainer paper are identified explicitly; no author code for
that paper was available.

## Data and classifier

- Imagenette-320 with the exact Table 5 sizes: 8,522 train, 947 validation,
  2,924 calibration, and 1,001 test images.
- The unpublished indices are replaced by a deterministic stratified split
  with seed 2025 and saved in `outputs/imagenette_split.json`.
- ResNet-50 initialized from ImageNet weights, 224px evaluation center crop,
  training-set channel normalization, and zero masking in normalized space.
- Best validation accuracy 100%; cached calibration accuracy 99.52%; cached
  test accuracy 99.60%.

## Recovered paper protocol

- Appendix-I SLIC is run directly on normalized image tensors with 50 target
  segments, compactness 10, sigma 1, and start label 1.
- Appendix-I calibration uses `np.percentile`, exposed as
  `quantile_mode="paper"`. The equation-consistent finite-sample statistic is
  still available as `quantile_mode="exact"`.
- Captum's default GradientSHAP settings are cached separately from the earlier
  16-sample/noisy ablation.
- KernelSHAP uses Captum defaults with 25 samples and raw scalar RGB elements
  as players (no feature mask). This reconstructs the nearly constant maps and
  large regions in the paper; the earlier SLIC-player interpretation was not
  comparable.
- FastSHAP follows the original FastSHAP authors' TensorFlow image notebook,
  translated to PyTorch: a three-channel zero-masking ResNet-50 surrogate,
  ResNet-50 explainer truncated at `conv4_block3_2_conv`, 14x14 players,
  per-class binary-logit link, no efficiency normalization, one paired sample,
  no efficiency penalty, batch size 32, and ImageNet initialization.

The original-style surrogate trained for 100 epochs; its best validation KL
was 0.1543 at epoch 95. The truncated-ResNet FastSHAP model early-stopped at
epoch 39; its best validation MSE was 2.5907 at epoch 29.

## 95% paper-protocol results

Numbers are `fidelity / mean selected-pixel fraction`; parentheses contain the
paper's Imagenette result.

| Explainer | Pixelwise | Superpixel | Scaled | Summed |
|---|---:|---:|---:|---:|
| Saliency | .934/.726 (.872/.674) | .967/.663 (.961/.589) | .954/.478 (.946/.479) | .931/.918 (.916/.877) |
| GradientSHAP default | .925/.920 (.902/.795) | .953/.645 (.970/.641) | .950/.445 (.940/.384) | .940/.946 (.908/.865) |
| KernelSHAP raw elements | .991/.943 (.960/.958) | .991/.944 (.957/.955) | .940/.908 (.955/.950) | .964/.909 (.989/.975) |
| FastSHAP original style | .936/.286 (.848/.374) | .942/.448 (.960/.367) | .936/.263 (.965/.337) | .955/.182 (.958/.782) |
| FastSHAP summed compatibility | - | - | - | .977/.726 (.958/.782) |

The strongest direct match remains Saliency + Scaled: fidelity 0.954 versus
0.946 and size 0.478 versus 0.479. KernelSHAP now matches the paper's region
sizes within roughly 1.1--6.6 percentage points, confirming that raw scalar
input elements—not SLIC regions—were the likely players.

The recovered FastSHAP recipe reduces the mean absolute size error for
Pixelwise/Superpixel/Scaled from about 0.263 (the original UNet attempt) to
about 0.081. Its Summed fidelity, 0.955, nearly equals the paper's 0.958, but
the equation-consistent descending attribution order produces a much smaller
region. Ordering by ascending absolute attribution gives 0.977/0.726 and is
much closer to the published 0.958/0.782. Because ascending importance order
conflicts with Equation (5), this is recorded as a paper-compatibility
ablation rather than made the default.

## Important negative results

- SLIC-player KernelSHAP produced 0.20--0.30 regions and was a protocol
  mismatch. Raw-element KernelSHAP is the supported reconstruction.
- A custom dual KernelSHAP solver did not reproduce Captum/sklearn coefficients
  and was removed; formal results use Captum's default solver.
- The newer PyTorch FastSHAP UNet with additive normalization, both with direct
  zero masking and with a mask-channel surrogate, does not reproduce the paper
  as closely as the original truncated-ResNet/logit implementation.
- Normalized-space SLIC and paper-percentile calibration change Saliency only
  modestly, showing that the conformal core was not the source of the large
  initial KernelSHAP/FastSHAP discrepancy.

## Main artifacts

- Paper PDF: `tmp/pdfs/paper_arxiv.pdf`
- Classifier: `outputs/imagenette_resnet50/best.pt`
- Original-style FastSHAP surrogate:
  `outputs/imagenette_fastshap_surrogate_original/best.pt`
- Original-style FastSHAP explainer:
  `outputs/imagenette_fastshap_original/best.pt`
- Cached arrays: `outputs/imagenette_cache/{calibration,test}`
- Paper-protocol results:
  `outputs/imagenette_results_protocol_ablation/results.json`
- Cached calibration scores:
  `outputs/imagenette_results_protocol_ablation/calibration_scores`

## Remaining reproducibility boundary

The conformal paper still omits image resolution/crop, split indices, model
training settings, attribution library versions, GradientSHAP parameters,
KernelSHAP parameters, the exact FastSHAP checkpoint, and the signed-attribution
handling for Summed Values. The present pipeline has reached the point where
the remaining numerical gaps are dominated by those unpublished choices—not
by local GPU capacity or a missing implementation stage.

## Figure 6 forensic check

- The exact Figure 6 source image is Imagenette validation image
  `n03028079/n03028079_76461.JPEG` (our calibration-cache index 2139).
- The published panel preserves the full 4:3 frame and resizes it to a square;
  it does not match our `Resize(short side) + CenterCrop(224)` evaluation
  transform. This is direct visual evidence of a preprocessing mismatch.
- With the paper-native full-frame input, our nearest-neighbor 14x14 FastSHAP
  map selects the same 19.3% region at 85%, 90%, and 95% confidence, unlike
  the paper's steadily expanding masks.
- Re-caching all 3,925 FastSHAP maps with bilinear upsampling and recalibrating
  does not solve the mismatch. Scaled fidelity/mean size at 85/90/95/99% is
  `.856/.163`, `.900/.195`, `.940/.249`, `.980/.378`, versus the paper's
  `.910/.202`, `.934/.248`, `.965/.337`, `.989/.452`. The visual masks still
  remain unchanged from 85% through 95% on the Figure 6 example.
- Therefore the main remaining FastSHAP gap is not interpolation alone. The
  strongest next hypothesis is the dataset-wide direct-resize preprocessing
  implied by Figure 6, which requires retraining the classifier, surrogate,
  and FastSHAP explainer under that transform.

## Additional paper-figure checks

- Figure 2's exact English Springer image was located at
  `val/n02102040/n02102040_7761.JPEG`, our test-cache index 194. Under the
  paper's Scaled Values function at 95% confidence, the paper reports a 13.6%
  FastSHAP region and a 31.4% GradientSHAP region. Our matched-image regions are
  38.3% and 38.8%, respectively; both masked images retain the English Springer
  prediction. Bilinear FastSHAP reduces its matched-image region to 27.1%, still
  roughly twice the paper's size.
- Figure 4 / Tables 3-4 were reproduced at the exact reported 85%, 90%, 95%,
  and 99% confidence points. Mean absolute curve errors (fidelity / size) are:
  Pixelwise `.061/.111`, Super-Pixels `.021/.089`, Scaled Values `.041/.045`,
  and Summed Values `.007/.541`.
- The Summed Values fidelity curve is nearly exact while its region-size curve
  is radically too small. This isolates a conformity-function interpretation
  mismatch rather than a classifier-fidelity problem. Scaled Values has the
  closest overall size curve, while Super-Pixels has the closest ordinary
  fidelity curve.

## Final unified 95% protocol run

- The default cached-experiment profile now targets the recovered paper
  protocol: normalized-tensor SLIC, Appendix-I percentile calibration, and the
  canonical Saliency, InputXGradient, Captum-default GradientSHAP, and
  raw-element KernelSHAP caches. FastSHAP is excluded from the default list.
- Summed Values inference now follows Equation (5) literally by ranking signed
  attributions in descending order and applying the learned budget to the
  signed cumulative sum. The former absolute cumulative behavior is retained
  explicitly as `summed_accumulation="absolute"`.
- Existing result rows are keyed by the Summed accumulation rule so corrected
  runs cannot be silently mistaken for legacy results.
- The full non-FastSHAP job and the matching FastSHAP evaluation are complete.
  The canonical 20-row comparison is in
  `outputs/imagenette_results_protocol_ablation/paper_comparison_0.95.md`.
- The closest ordinary conformity-function matches at 95% are Saliency Scaled
  (`.954/.478` versus `.946/.479`), GradientSHAP Super-Pixels
  (`.953/.645` versus `.970/.641`), and KernelSHAP Pixelwise
  (`.991/.943` versus `.960/.958`), where each pair is fidelity/mean size.
- InputXGradient reaches `.954/.616` for Super-Pixels and `.947/.565` for
  Scaled Values, versus `.960/.561` and `.938/.499` in the paper.
- Literal signed Summed inference is close for Saliency (`.931/.918` versus
  `.916/.877`) but exposes the paper ambiguity for FastSHAP: fidelity is exact
  to three decimals (`.958`) while size is `.227` rather than `.782`.
- Applying the empirical `ascending_absolute` compatibility rule to every
  explainer does not provide a global explanation: at 95% it makes Saliency,
  InputXGradient, and GradientSHAP masks approximately `.990`, `.981`, and
  `.980`. It is only unusually helpful for FastSHAP, so it cannot be adopted as
  the paper-wide definition without unpublished method-specific logic.

## GradientSHAP Figure 2 parameter probe

- A 48-setting single-image sweep tested zero, black/white, and eight-image
  background distributions with 1/5/16/32 samples and stdev 0/0.05/0.1/0.2.
- The most paper-like attribution density by visual inspection used black/white
  baselines, 32 samples, and stdev 0.1.
- Full calibration and test caches for this candidate are complete. On the
  exact Figure 2 image its Scaled-95% region is 33.18%, much closer to the
  paper's 31.4% than Captum-default's 38.82%.
- It is not a global replacement: at 95%, its Pixelwise result is
  `.911/.903`, Super-Pixels `.967/.458`, Scaled `.965/.277`, and signed Summed
  `.993/.994`. The default variant is closer to the paper's dataset-level
  Super-Pixels and Scaled region sizes.

## Full-frame stretch preprocessing branch

- Figure 6 shows the complete 4:3 source frame stretched to a square, so a
  separate end-to-end branch was trained with `Resize((224, 224))`: classifier,
  FastSHAP surrogate, FastSHAP explainer, attribution caches, and conformal
  evaluation all use the same transform.
- The stretch classifier reaches `.99795` calibration accuracy and `.99700`
  test accuracy. The original-style FastSHAP surrogate trained for 100 epochs;
  the explainer selected epoch 47 and stopped at epoch 57.
- At 95%, direct stretch makes Super-Pixels much more paper-like across all
  five explainers. Mean absolute fidelity error falls from `.0162` to `.0042`,
  with mean absolute size error changing from `.0450` to `.0429`.
- The improvement is not universal. Across all 20 points, fidelity MAE falls
  from `.0272` to `.0226`, but size MAE rises from `.0857` to `.1034`.
  FastSHAP Scaled and Summed masks become especially too small.
- The Figure 6 FastSHAP example now expands across confidence levels (nearest
  areas `.1293/.1688/.1800/.3149` at 85/90/95/99%), confirming that input
  geometry mattered, but its regions remain coarser and smaller than the
  paper's (`.202/.248/.337/.452` dataset means).
- Bilinear FastSHAP upsampling does not resolve the stretch discrepancy: at
  95% its Scaled result is `.949/.159`, versus `.935/.161` for nearest and
  `.965/.337` in the paper.
- Stretch KernelSHAP is the clearest numerical improvement. At 95%, its
  Pixelwise, Super-Pixels, Scaled, and Summed results are respectively
  `.959/.942`, `.959/.942`, `.951/.920`, and `.962/.896` (fidelity/size).
  Its four-method fidelity MAE drops from `.0262` under center crop to `.0085`
  under stretch, while size MAE remains similar (`.0334` to `.0343`).
- Raw-element KernelSHAP with only 25 coalition samples is extremely
  underdetermined. sklearn's singular-value cutoff leaves an almost constant
  attribution map; a mathematically equivalent row-Gram solve agrees to
  roughly `1e-8` absolute error but changes the top-pixel ordering. Therefore
  apparently superior KernelSHAP numbers must not be interpreted as a robust
  method advantage, and canonical results retain Captum's sklearn solver.
- Canonical stretch results and the paper comparison are in
  `outputs/imagenette_results_stretch/results.json` and
  `outputs/imagenette_results_stretch/paper_comparison_0.95.md`.

## Verification

- `python -m unittest discover -s tests -v`: 8/8 tests pass.
- The final comparison table is generated by
  `python scripts/summarize_imagenette_results.py`, which now filters the exact
  protocol and disambiguates Summed ablations instead of mixing historical
  result rows.
