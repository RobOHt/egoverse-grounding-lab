# EgoVerse Grounding Lab

Cross-modal temporal grounding, real vision-language hallucination adjudication, multimodal post-training verifier benchmark, and live-verified loader fix built on **493 public Mecka AI EgoVerse episodes** (`2,189` `annotation_v1` spans, `1,685` contiguous current transitions, `164` matched local preview MP4s, `556` frames scored with `google/siglip-base-patch16-224`).

**Live workbench:** https://roboht.github.io/egoverse-grounding-lab/  
**Repository:** https://github.com/RobOHt/egoverse-grounding-lab

![EgoVerse Grounding Lab overview](docs/uat/01-overview.png)

## Why I built this

While inspecting Mecka AI's public EgoVerse Explorer (`partners.mecka.ai/egoverse`), the Research Workbench, and 493 public Mecka Zarr v3 episodes, four concrete multimodal grounding failures surfaced that upstream `validate.py` passes silently and neither public explorer displays:

1. **Boundary velocity inversion (`Wilcoxon p = 1.3e-60`).** Across `1,596` contiguous current-generation transitions with full ±3 s context, median 3D camera-frame wrist speed peaks at exact `Δt = 0.000 s` (`1.42x` local median, `0.1737 m/s` vs `0.1102 m/s` edge baseline). Only `14.0%` of cuts land on a motion trough, while `23.0%` cut at high velocity (`>= 75th pct` and `>= 0.25 m/s`) and `6.1%` (`102` cuts) slice straight through a local speed peak (for example `69b92ded` at `f=1680` with `L=1.11 m/s, R=0.82 m/s`). Under `ZarrAnnotationCutoffDataset`, repeat-padding at `end_idx` freezes action targets mid-reach.
2. **Bimanual laterality vacuum.** Mecka contributes 100% of segment-annotated rows in EgoVerse (`23,289 / 23,289` active DB rows), yet only **`1 / 2,189` (`0.046%`)** spans explicitly mention `"left hand"` or `"right hand"`. In 3D camera-frame kinematics, **`32.8%` (`621 / 1,893`)** of active current spans (`>= 1 s`) are `>= 2x` single-hand dominant (`16.8%` `>= 3x`, `5.5%` `>= 5x`), creating arm-assignment ambiguity for bimanual VLA policies.
3. **Bidirectional hallucinations and static-VLM direction blindness.** Joining the 493 Zarr stores against Explorer DB rows (`38` active annotated overlaps with local MP4s) reveals that both Zarr human spans and Explorer DB VLM descriptions hallucinate: `69b5685b` (cookie fondant, rolling pin, cookie cutters) is labeled `"carve clay with scalpel"` in all 4 Zarr spans, while `696e88c5` (foam letter scrap removal) is hallucinated as `"drawing"` with a black pen tracing `'M-E-M-B-E-R'` in the live Explorer UI. Scoring `556` real frames across `43` MP4s with `google/siglip-base-patch16-224` shows strong zero-shot separation on object mismatches (`0.9654` AUROC), while forward-vs-reversed prompts on 6 verified transport episodes (`696ac826`, `69b4a042`, etc.) yield mean `|Δcos| = 0.0051` (`6 / 6` static-VLM blind), proving quantitatively why single-frame image-text encoders fail silently on transport direction.
4. **Verified off-by-one EOS bug in `GaTech-RL2/EgoVerse` (`ZarrActionExpertDataset`).** `CONTRIBUTING_DATA.md` §8.1 defines `end_idx` as exclusive, yet `egomimic/rldb/zarr/zarr_dataset_action_expert.py` (commit `9a4194b`, lines 69 and 146) maps `range(start_idx, end_idx + 1)` and reads `eos = end_idx` inclusively. Across our 403 annotated Mecka episodes:
   - On **`162 / 259` (`62.5%`)** unpadded episodes, reading `eos = T` raises `IndexError` (verified live on `696ac826`, dropping `943` frames), causing silent resampling that drops **`79,876 / 621,246` (`12.86%`)** of current annotated frames (every terminal task-completion span).
   - On **`135 / 144`** zero-padded `mono` episodes (verified live on `6a118f84`, `T = 3599, shape = 3600`), reading `eos = T` succeeds without raising and **silently feeds all-zero `obs_head_pose` and zero keypoints as the EOS goal**.
   - Across all **`1,786`** contiguous interior transitions, `_annotation_text_for_frame(eos)` leaks the next span's caption into the current sample's EOS text.

## What this workbench does

| Tab | Capability | Key Verified Result |
|:--|:--|:--|
| **Overview** | Corpus metrics, event-triggered velocity inversion curve (before vs snapped across `0.25s..1.5s`), Concept x Mecka gap context, searchable 493-episode table | At `W = 0.50 s`, velocity troughs rise `14.0% -> 71.6%` and high-vel cuts drop `23.0% -> 0.0%` (`92.5%` troughs at `W = 1.00 s`, median shift `0.60 s`) |
| **Timeline Workbench** | Interactive scrubber over 16 visually verified episodes with 2D skeleton-overlaid keyframes, 3D L/R velocity curves, shaded OOV zones, live `0.0s..1.5s` boundary-snap slider, SigLIP curve overlay, and opt-in live Mecka R2 video | Live before-vs-after boundary snapping and 3D-grounded `hand-action-object` laterality enrichment |
| **Adjudicator** | Side-by-side DB vs Zarr vs Zarr-attr vs real `google/siglip-base-patch16-224` scores, live human relabeling with real-time Cohen's kappa and confusion matrix, plus static-VLM direction-blindness proof | Exposes bidirectional hallucinations (`69b5685b`, `69b1c3d0`, `696e88c5`, `696baeb8`, `69ba0099`) and `|Δcos| = 0.0051` direction blindness |
| **Verifier & Post-Training** | 6-defect benchmark (`Kinematics-Only` vs `SigLIP-Only` vs `Fused`, grouped into Visible Omission vs Silent Substitution), live ROC/threshold tuner, 5-slider GRPO reward tuner, and downloadable DPO JSONL | Fused macro AUROC **`0.9942`** vs Kinematics `0.9163` (blind to `wrong_object` at `0.5000`) and SigLIP `0.7008` (catches `wrong_object` at `0.9654`, blind to `wrong_hand` at `0.5029`); **`54`** real DPO preference pairs exported |
| **EOS Patch & Linter** | Interactive `ZarrActionExpertDataset` bug simulator on real Zarr probes, copyable unified diff (`patches/zarr_action_expert_eos_fix.patch`), 15/15 pytest results, and 10-rule multimodal `annotation_v1` linter | Patch applies cleanly via `git apply --check` to `GaTech-RL2/EgoVerse@9a4194b`, recovering `79,876` frames and eliminating `135` zero-padded mono EOS reads |

## Honest limits

- `google/siglip-base-patch16-224` is a single-frame image-text encoder run on CPU (`556` frames across `43` MP4s), not a native multi-frame video LLM; as the Adjudicator tab documents, it fails silently on action direction reversals and can be distracted by shared background nouns (for example `"plastic cups"` in `696baeb8`).
- The kinematics-anchored boundary snapper optimizes 3D hand-speed dwell troughs rather than visual contact states; on fine micro-motion bench tasks like multimeter probing (`696be442`, `95.3%` strict idle), low wrist speed reflects real precision work rather than a pause.
- The 54 exported DPO preference pairs and 6-defect verifier benchmark derive from our 493-episode public sample and deterministic/SigLIP scoring rather than a retrained policy checkpoint or multi-rater human annotation study.
- Zero operator IDs or user-identifying fields are exported anywhere in the repository or deployed assets (enforced by automated pytest privacy assertions).

## Architecture and reproduction

```text
egoverse-grounding-lab/
├── patches/zarr_action_expert_eos_fix.patch   # Unified diff against GaTech-RL2/EgoVerse@9a4194b
├── pipeline/
│   ├── egoverse_grounding/                    # Kinematics, DP snapper, laterality, SigLIP scorer, verifier, DPO builder, linter
│   └── tests/                                 # 15 pytest checks (live Zarr EOS probes, patch apply, invariants, schema, zero-PII)
├── web/                                       # Vite + React 19 + TypeScript + Tailwind v4 static workbench
│   ├── public/data/                           # Verified JSON artifacts + dpo_pairs.jsonl
│   ├── public/frames/                         # 68 skeleton-overlaid 480x270 verification keyframes
│   ├── src/lib/groundingEngine.test.ts        # 24 Vitest unit tests
│   └── e2e/uat.spec.ts                        # Playwright end-to-end acceptance suite
└── docs/uat/                                  # Live UAT screenshots
```

### Verification commands

```bash
# Python pipeline tests (15/15 passing, including live Zarr EOS probes & zero-PII check)
cd pipeline
pytest -v

# Frontend typecheck, unit tests (24/24 passing), and production build
cd ../web
npm run typecheck
npm run test
npm run build

# End-to-end browser acceptance tests against live or local URL
UAT_URL=https://roboht.github.io/egoverse-grounding-lab/ npx playwright test e2e/uat.spec.ts
```

Built by Robin Zhong with coding agents.
