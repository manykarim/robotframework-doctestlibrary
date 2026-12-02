# Design: colour-check

## Context

- **Grayscale only.** `Page.compare_with` computes SSIM and the absolute difference on grayscale images, after painting masks onto both images.
- **Rescue paths.** `compare_images` then rescues failing pages through pixel budgets, `ignore_antialiasing`, watermark rules, `check_text_content` and `move_tolerance`, all in grayscale or text. The final `if not similar:` builds the failure (message, regions, highlight, sidecar).
- **Spike.** `scratchpad/issues/spike-C/colour_check.py` measured the guarded detector: 0 false positives on 52 noise pairs, and 0 flips in 336 unit and 99 acceptance tests when patched into the comparison.

## Goals / Non-Goals

**Goals**
- Catch colour changes of equal brightness by default, with no new false failures on rendering or compression noise.
- A colour failure is as reviewable as any other failure.

**Non-Goals**
- Colour-aware SSIM, colour budgets or pixel classification.
- Thin (1–2 px) coloured lines. The 7×7 blur that makes the detector immune to chroma subsampling also attenuates them. Documented limit.

## Decisions

### D1 Detector (`DocTest/ColourCheck.py`)
```python
def colour_only_mask(a, b, window=7, chroma=20, grey=20):
    la, lb = (cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32) for x in (a, b))
    dc = np.sqrt((cv2.blur(la[..., 1:] - lb[..., 1:], (window, window)) ** 2).sum(-1))
    dg = cv2.blur(cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY),
                              cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)).astype(np.float32), (window, window))
    return (dc > chroma) & (dg <= grey)
```
- The module also returns the chroma magnitude as a uint8 image for review (×4, clipped).
- Inputs that are not 3-channel are converted, so a grayscale reference against a colour candidate is compared in colour.

### D2 Where it runs
- **Placement.** Right before the final `if not similar:` of a page, so it runs after every rescue path (budgets, `ignore_antialiasing`, `move_tolerance`) and none of them can override it.
- **Conditions.** It runs only when:
  - the page is `similar`;
  - `check_color` is on (keyword argument, else library setting);
  - no watermark handling is configured (`watermark_file` / `ignore_watermarks`);
  - the page was not rescued by `check_text_content` (a flag set where text comparison turns a failing page into a passing one);
  - `absolute_diff` is not `None` (not pixel-identical);
  - the shapes match.

  Watermarks: there are three acceptance branches, and a coloured watermark accepted by `threshold` would otherwise fail, so watermark handling switches the check off. This is documented.
- **Movement.** Areas accepted by `move_tolerance` (the difference rectangles, grown by the tolerance) are removed from the colour mask, so a moved coloured element over a background of similar brightness cannot fail. Colour changes elsewhere still count.
- **Masks.** It uses `ref_page.image` and `cand_page.image`, which already have masks painted identically on both, so masked areas cannot differ.
- **LLM.** It runs before the LLM step, so the colour failure is part of `detected_differences` and `llm_override` can still approve it.

### D3 Failure reporting
- **On failure:**
  - `similar = False`;
  - `diff_rectangles_cache` holds the colour regions: `_small_difference_regions` on the mask, merged and capped at 50;
  - `thresh` is the colour mask as uint8 0/255 (a boolean array would crash `cv2.dilate` in the highlight);
  - `absolute_diff` is the chroma image (so the saved diff is not black);
  - the message is "Colour differences detected: N px (r%) changed colour at the same brightness (color_threshold=…)";
  - a page note is added.
- **Regions.** They come from `_small_difference_regions` on the chroma image masked to the colour-only pixels, so they are ranked by strength.
- **Sidecar.** `settings` record `check_color` and `color_threshold`. The status, regions and images go through the existing path.

### D4 Arguments
- `check_color: Optional[bool] = None` and `color_threshold: Optional[float] = None` are appended to the `Compare Images` signature, before `**kwargs`.
  - `color_threshold=None` follows `threshold`. The review suggested a strict separate default, but the acceptance suite showed the cost: `Compare.robot` accepts the different Beach photos with `threshold=0.05`, and they have 31 colour-only pixels (0.015%). A default of 0 would fail every suite that loosened `threshold` to accept differences.
  - With the default `threshold=0` the check is strict. An explicit `color_threshold` decouples the two.
  - `None` follows the library import option `check_color=True`, so suites can opt out once.
  - Values are coerced with `_as_bool` and `float`; a `color_threshold` outside [0, 1] raises `ValueError`.
- `WebVisualTest` forwards them through `**kwargs` like every other option.
- The keyword-surface baseline is regenerated for the addition.

## Risks / Trade-offs

- **[Grayscale baselines against colour candidates now fail]** → Intended; it is a real difference. Release note and `check_color=False`.
- **[Cost]** → About 126 ms per A4 page at 200 dpi, only for accepted, non-identical pages.
- **[A colour-noise source the spike did not cover]** → `color_threshold` gives a share-based escape; the default stays strict.

## Migration Plan

Ships in 0.37.0 under "Breaking: stricter comparisons".

## Open Questions

None.
