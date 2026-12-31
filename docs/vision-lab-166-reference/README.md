# Vision Lab #166 reference

Open the [40-page PDF](Vision-Lab-Reference.pdf) or open the
[HTML guide](index.html) locally to navigate and zoom. Each screenshot has
its own page. The guide works offline with the adjacent `pages/` and
`screenshots/` folders.

## Sanitized capture findings

See [detailed evidence boundaries](FINDINGS.md) for the self-contained findings
and the distinction between the two preview sessions.

- The CPU preview started successfully. Gradio returned HTTP 200 and reported
  818 components and 251 event bindings on 31 December 2026.
- The earlier supplied validation log contained 3 tracebacks. A separate CPU
  preview session on 31 December contained 11. Both runs reported the same
  deliberate layout-preview message. The later log did not identify
  individual buttons or event times.
- The Colab runtime had no Drive mount. Local rclone access worked separately.
  The LoRA count of zero tells us nothing about the contents of Drive. The
  preview did not verify saving, dataset access, inference or training.
- Images 01–36 show all tab paths with visible accordions expanded. Some
  parent tabs repeat their default child view. Images 37–38 show settings
  revealed only in the browser, without running their callbacks.

## Screenshots

Each link is a repository-relative PNG and opens directly on GitHub.

1. [01 — Generate](screenshots/01-generate.png) — Default Generate view with the Qwen-Image 2.1 route and console.
2. [02 — Generate: Qwen-Image 2.1](screenshots/02-generate__qwen-image-2-1.png) — Prompt, reference upload, text encoder, and LoRA controls.
3. [03 — Generate: Ideogram 4.6](screenshots/03-generate__ideogram-4-6.png) — Ideogram form, encoder comparison, and caption outputs.
4. [04 — Detect & segment](screenshots/04-detect-segment.png) — Detect-and-segment parent view and tool navigation.
5. [05 — Detect & segment: YOLO26](screenshots/05-detect-segment__yolo26.png) — YOLO26 overview with shared detector controls.
6. [06 — YOLO26: Image](screenshots/06-detect-segment__yolo26__image.png) — Single-image input, settings, and result area.
7. [07 — YOLO26: Video](screenshots/07-detect-segment__yolo26__video.png) — Video input and run interface.
8. [08 — SAM 3 Ultra](screenshots/08-detect-segment__sam-3-ultra.png) — SAM 3 Ultra overview and four input modes.
9. [09 — SAM 3 Ultra: Concepts](screenshots/09-detect-segment__sam-3-ultra__concepts.png) — Phrase-based object outlining controls.
10. [10 — SAM 3 Ultra: Exemplars](screenshots/10-detect-segment__sam-3-ultra__exemplars.png) — Example-box and class-name controls.
11. [11 — SAM 3 Ultra: Click](screenshots/11-detect-segment__sam-3-ultra__click.png) — Point and box-coordinate selection controls.
12. [12 — SAM 3 Ultra: Boxes from YOLO26](screenshots/12-detect-segment__sam-3-ultra__boxes-from-yolo26.png) — Detector-to-segmentation handoff controls.
13. [13 — SAM 3 concepts](screenshots/13-detect-segment__sam-3-concepts.png) — Phrase-based segmentation with overlay selected.
14. [14 — SAM 3 concepts: Overlay](screenshots/14-detect-segment__sam-3-concepts__overlay.png) — Combined-result panel.
15. [15 — SAM 3 concepts: Masks](screenshots/15-detect-segment__sam-3-concepts__masks.png) — Individual-mask result panel.
16. [16 — SAM 3 classes](screenshots/16-detect-segment__sam-3-classes.png) — Class-name entry and settings panel.
17. [17 — Relations](screenshots/17-detect-segment__relations.png) — Object-relationship workflow overview.
18. [18 — Relations: Triplets](screenshots/18-detect-segment__relations__triplets.png) — Human-readable relationship output view.
19. [19 — Relations: JSON](screenshots/19-detect-segment__relations__json.png) — Structured relationship output view.
20. [20 — Sort & check](screenshots/20-sort-check.png) — Sorting and checking tools overview.
21. [21 — Similarity](screenshots/21-sort-check__similarity.png) — Image-comparison controls and pair-results area.
22. [22 — Few-shot](screenshots/22-sort-check__few-shot.png) — Class slots with expanded controls.
23. [23 — Culling](screenshots/23-sort-check__culling.png) — Culling workflow overview.
24. [24 — Culling: Scan](screenshots/24-sort-check__culling__scan.png) — Photo and folder scan inputs.
25. [25 — Culling: Review](screenshots/25-sort-check__culling__review.png) — Ranking, burst, replacement, and undo controls.
26. [26 — Culling: Map](screenshots/26-sort-check__culling__map.png) — Map control and display area.
27. [27 — Culling: Export](screenshots/27-sort-check__culling__export.png) — Report, ZIP, captions, and save controls.
28. [28 — Face age](screenshots/28-sort-check__face-age.png) — Image input, estimate action, and settings.
29. [29 — NSFW check](screenshots/29-sort-check__nsfw-check.png) — Content-check overview with Regions selected.
30. [30 — NSFW check: One image](screenshots/30-sort-check__nsfw-check__one-image.png) — Single-image result routes.
31. [31 — NSFW check: Regions](screenshots/31-sort-check__nsfw-check__one-image__regions.png) — Detection-region output view.
32. [32 — NSFW check: Censored](screenshots/32-sort-check__nsfw-check__one-image__censored.png) — Processed-image output view.
33. [33 — NSFW check: Batch](screenshots/33-sort-check__nsfw-check__batch-up-to-200.png) — Batch content-check interface.
34. [34 — Dataset & train](screenshots/34-dataset-train.png) — Dataset and training workflow overview.
35. [35 — Dataset](screenshots/35-dataset-train__dataset.png) — Dataset creation, import, labelling, and split controls.
36. [36 — Train](screenshots/36-dataset-train__train.png) — Dataset/model selection, run settings, and export controls.
37. [37 — Qwen settings (supplemental)](screenshots/supplemental-qwen-settings-browser-revealed.png) — Browser-only Qwen folder, generation, mask, and outpainting settings.
38. [38 — Ideogram settings (supplemental)](screenshots/supplemental-ideogram-settings-browser-revealed.png) — Browser-only Ideogram folder and shared generation settings.

The HTML pages in `pages/` provide a full-screen, per-view offline reader for
the same screenshots.
