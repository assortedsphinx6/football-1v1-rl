# Calibration presentation handoff

Two editable 16:9 slides for the December 7, 3 PM Chicago presentation. Slide 1 explains why the 8–12 m release range was retained and shows release-depth coverage, nominal and affine medians, and the small central-lane sample. Slide 2 shows why reach merits a sensitivity caveat and distinguishes observational checks from fixed geometry and model assumptions.

- [Editable PowerPoint](calibration_slides.pptx) contains native text, three editable charts with embedded data, and speaker notes with source links.
- [Editable chart values](calibration_plot_data.csv) contain only aggregate figure values. [Attribution and interpretation notes](references.md) document the first-party sources and limits.
- Branch `presentation-mohzak-calibration` derives from the assigned integrated commit `a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`. Presentation contents derive from calibration commit `89367a9bedb4168ff569aceae57e87646e943779`. The design extension now has a separate [Reactive Feint report](https://github.com/assortedsphinx6/football-1v1-rl/blob/54301c213be16ea83d90526de6ca152ead357714/results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md).

## Review notes

- The owner retained the physical defaults. Six of 13 central shots were inside the controlled 8–12 m interval. Central medians were 10.24 m nominal and 9.80 m affine. Use the 90-shot pooled distribution to show the variation around the controlled simulator setting.
- Moving the timestep away from the 0.05 s default shifted prevention by at most 3 percentage points for the three plotted keepers. Changing the 0.7 m reach shifted it by up to 14 percentage points. Keep that difference scoped to the tested development scenarios.
- The earlier 137-file clean rerun reproduced the aggregate JSON byte for byte and used the same author. This presentation review used saved outputs and performed zero simulator interactions and zero new source analysis runs.
- Both slides were rendered from the final PowerPoint package and visually reviewed. The package check verified two slides, three native charts and three matching embedded data workbooks, with both speaker-note bodies intact. Verification used exported structure and render previews.

Deck SHA-256 `5fe7d1cd132d550f9b3ea512fc97af7ef0addc897a04791817eef2fc5508e2c8`. The remote Git commit identifies this four-file package.
