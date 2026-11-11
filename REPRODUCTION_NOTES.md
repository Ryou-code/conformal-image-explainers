# Reproduction notes for arXiv:2509.21209

This repository is an independent implementation from the equations and the
pseudocode in the paper. It is not author code.

## What is specified

- A ResNet-50 black-box classifier is trained per dataset.
- Images are normalized by the training-set channel mean and standard
  deviation. A zero baseline is therefore the channel-wise training mean.
- The evaluation split is divided into disjoint calibration and test subsets.
- Candidate attribution thresholds are the 1st through 99th percentiles.
- SLIC uses 50 segments, compactness 10, sigma 1, and start label 1.
- The four scores are Pixelwise, Super-Pixels, Scaled Values, and Summed
  Values.
- Fidelity is agreement between the full-image and masked-image predictions;
  efficiency is the selected region's pixel fraction.

## Information missing from the paper

The paper does not report image resolution, resize/crop policy, data
augmentation, optimizer, learning rate, scheduler, batch size, epoch limit,
early-stopping patience, pretrained initialization, random seeds, attribution
package versions, explainer hyperparameters, FastSHAP training settings, or the
channel-reduction convention for RGB attributions. Exact table reproduction is
therefore underdetermined without author clarification.

## Internal inconsistencies that affect results

1. Equation (4) calls `rho` a *proportion*. Appendix I compares an integer
   overlap count with `rho` and defaults to 100 pixels. The implementation
   supports both: use a float in `(0, 1]` for a proportion or an integer for an
   absolute count. `rho=100` is the appendix-compatible choice.
2. The pseudocode uses `np.percentile(scores, epsilon)`. The main equation has
   a finite-sample `+1` correction. The implementation uses the exact order
   statistic implied by the equation; at large calibration sizes the
   difference is usually one neighboring order statistic.
3. The 1--99 percentile grid omits the full-image mask. If none of the 99 masks
   preserves a calibration prediction, the paper pseudocode leaves that score
   at negative infinity. This implementation preserves that behavior so the
   resulting lower threshold becomes conservative.
4. Equation (5) scores a set with `sum(abs(phi))` but defines its inference set
   using `sum(phi)`. The paper-profile implementation now follows that literal
   distinction: it ranks by descending signed attribution and applies the
   learned budget to the signed cumulative sum. The previous absolute
   cumulative implementation remains available as
   `summed_accumulation="absolute"`. Crossing can only be enabled for absolute
   accumulation because a signed cumulative sequence is not monotone. The
   published FastSHAP Summed result is much closer if features are instead
   ordered by *ascending* absolute attribution; that empirical ablation remains
   available as `summed_order="ascending_absolute"` and is not the default.
5. The theorem states that an omitted *feature* is controlled, while the
   empirical metric is whole-prediction agreement. The implementation tests the
   operational criterion used during calibration: agreement of argmax classes.
6. The proof equates omission of an essential feature with the event that the
   test example's maximal preserving threshold is below the calibrated
   threshold. It also implicitly needs prediction preservation to be monotone
   when lower thresholds add pixels. Arbitrary image classifiers do not satisfy
   that monotonicity: adding baseline-replaced pixels can change a class and
   later change it back. The conformal order statistic itself is valid for the
   scalar score under exchangeability, but the advertised per-feature guarantee
   needs additional assumptions not stated in the paper. Empirical fidelity
   must therefore be checked rather than inferred from the theorem alone.
7. Appendix I applies SLIC to an `images` tensor without saying whether it is
   normalized or denormalized. SLIC geometry can change under channel-wise
   normalization. The closest appendix-compatible run segments normalized
   tensors directly; the display-space alternative is retained.
8. The conformal paper omits all FastSHAP details. The closest defensible
   implementation is recovered from the original FastSHAP authors' image
   notebook: a three-channel zero-masking surrogate, ResNet-50 truncated at
   `conv4_block3_2_conv`, a 14x14 player grid, the binary logit link applied to
   each class probability, no efficiency normalization, one paired coalition
   sample, and no efficiency penalty.

## Recommended reproduction ladder

1. Validate the conformal layer on the included synthetic smoke experiment.
2. Use one dataset (Imagenette is the easiest fully public option), one trained
   ResNet-50, and Saliency/InputXGradient first.
3. Freeze the classifier, data split, images, predicted labels, and attribution
   tensors. Compare all four conformity functions on exactly those artifacts.
4. Add GradientSHAP, then KernelSHAP. Train FastSHAP last because it introduces
   another learned model and the largest set of unspecified choices.
5. Run at least five split/seed repetitions and report both mean and standard
   deviation; the paper gives no seed protocol.
