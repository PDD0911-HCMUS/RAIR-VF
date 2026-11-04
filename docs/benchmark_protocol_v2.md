# RAIR Benchmark Protocol V2

## Status

This is the protocol specification for the replacement benchmark runs. It is not a
description of the old `train_2000` results and does not certify a server run.
No retrieval experiment, image generation, database migration, or user simulation
was launched while preparing this document.

Confirmed with the user: Gemma receives textual captions and visual facts only.
Candidate images in block D of `Images/miru_poster_9.png` are displayed to the user;
they are not image inputs to Gemma. The user simulator separately sees the target.

Confirmed with the user: use the official initial caption for the primary
comparison, and retain VLM-generated initial queries as a separately named
secondary condition. These conditions must not be silently mixed.

The machine-readable specification is `Experiments/protocol_v2.json`.
It is a specification, not an already implemented E3 CLI configuration.

## Verified Public Artifacts

The preparation script downloaded upstream metadata and validated the following:

| Artifact | Verified count | Identity/coverage check |
|---|---:|---|
| ChatIR VisDial search space | 50,000 images | Identical bytes and IDs to PlugIR's search space |
| ChatIR VisDial validation queries | 2,064 target images | Identical to PlugIR's query file; every target is in the gallery |
| Flickr30K Entities train/val/test union | 31,783 images | 29,783 + 1,000 + 1,000, with no split overlaps |
| ImageScope's linked Flickr test CSV | 1,000 target images | Every target belongs to the 31,783-image gallery |
| Captions in that CSV | 5,000 queries | Exactly five captions per target image |

The VisDial gallery's raw SHA-256 is
`8a32638192419131513f2e5a6e5159d191de6789678fb3b1faa18e1ab46b44af`.
The VisDial query file's raw SHA-256 is
`6db15734e21df441c932b84cf538ba660350e82dcb18e5d3ab8d0f99691cd210`.

Important: the ImageScope Flickr test IDs are not the Entities `test.txt` IDs.
Their overlaps with the Entities splits are 944 train, 31 validation, and 25 test
images. Query membership must follow the explicit benchmark manifest, not a DB
filter named `test`. Development/tuning images must exclude these target IDs,
regardless of their Entities split labels.

Sources:

- ChatIR protocol: https://github.com/levymsn/ChatIR/tree/main/ChatIR_Protocol
- ChatIR query file: https://github.com/levymsn/ChatIR/tree/main/dialogues
- PlugIR protocol: https://github.com/Saehyung-Lee/PlugIR/tree/main/Protocol
- ImageScope dataset instructions: https://github.com/pengfei-luo/ImageScope#datasets
- ImageScope paper, Table 1: https://zhoujingbo.github.io/paper/2025ImageScopeWWW.pdf
- Flickr30K Entities split files: https://github.com/BryanPlummer/flickr30k_entities

Source URLs, original file hashes, derived manifest hashes, and checks are stored
in `results/protocol_v2/manifest_audit.json`.

## Evaluation Tracks

| Track | Distinct targets | Official caption queries | Gallery | Interaction budget |
|---|---:|---:|---:|---|
| A: VisDial, primary comparison | 2,064 | 2,064 | Exact released 50,000-image manifest | t=0, then up to 10 refinements |
| B: Flickr, supplementary interactive evaluation | 1,000 | 5,000 | Explicit full 31,783-image manifest | t=0, then up to 10 refinements |
| C: Flickr, optional ImageScope-compatible TIR control | 1,000 | 5,000 | Exact linked 1,000-image test gallery | Single-shot only |

Under official-caption initialization, all five Flickr captions define separate
episodes, with unique query IDs and the same target image. Thus Track B has 5,000
episodes, not 5,000 distinct target images. Use all captions, not a favorable
selection. Confidence intervals must cluster these episodes by target image.

Track A aligns the released target and gallery manifests shared by ChatIR/PlugIR
and referenced by ImageScope. It does not by itself reproduce their simulators,
prompts, retrievers, or complete interaction protocols.

Track B follows the large-gallery interactive design but its exact gallery-ID
equivalence and query-ID equivalence to ChatIR's Flickr experiments have not been
established. Do not label it an exact ChatIR reproduction. The use of the same
Flickr test captions as ImageScope does not make its larger interactive gallery
equivalent to ImageScope's 1K-image TIR benchmark.

Track C is optional and separate. It is a single-shot retrieval control; QVFS
suggestions cannot improve its ranking through feedback because it has no next
interaction. Do not use it as evidence for the benefit of multi-turn interaction.

Report t=0..5 in the primary turn-wise tables and t=0..10 in the extended results.
These are checkpoints of one run, not independently selected trajectories.

## Pipeline Corresponding To The Poster

### Offline Candidate Metadata

For every gallery image, prepare a global description `d_i`, a fact collection
`F_i`, and image/description embeddings. Freeze their generation source, prompt,
model revision, precision, and content hashes before benchmark evaluation.

For the replacement main benchmark, the recommended metadata source is the same
image-only offline VLM for every gallery image, including targets and distractors.
Use a single global description and at most 12 concise, grounded facts per image.
This is a change from the previous annotation-derived metadata and must be stated
in the method and appendix. Annotation-derived metadata can be a separately
versioned supplementary condition, not silently mixed into the primary index.

The offline generator receives only the candidate image. It must not receive
the benchmark query caption, target designation, evaluation dialogue, target
rank, or future feedback. Do not copy official query captions into indexed
descriptions or facts: that would make caption-only retrieval artificially easy.

Metadata coverage must be uniform across the gallery. Supplying human QA facts
only for the VisDial validation targets while leaving distractors without facts
would create a target-dependent metadata advantage.

Do not overwrite the old DB entries. Identify the new corpus and metadata version
explicitly, using new tables or an immutable corpus/version key.

### A. Dialogue Context And Query Rewriting

For the primary recommended setting, the initial user message Q_0 is the official
caption in the query manifest. All methods receive the same initial message.
Each method may apply its documented preprocessing, including RAIR rewriting;
equal input captions do not imply equal rewritten queries or equal turn-0 ranks.

At t=0, H_0 contains Q_0. After result R_0, the system produces S_0 and the user
provides Q_1. Then H_1=(Q_0,S_0,Q_1), and the process continues analogously.
RAIR maintains the accumulated accepted constraints and rewrites them into q_t.

The VLM-generated-Q_0 condition preserves the earlier natural-user experiment,
but must have its own manifest, fixed initialization, result names, and protocol
label. It must not be compared as if it used the published initial captions.

### B. Retrieval

- Backbones: `openai/clip-vit-base-patch32` and `google/siglip-base-patch16-224`.
- Prepare and query retrieval embeddings in float32; keep model revision and
  preprocessing identical between indexing and online query encoding.
- Settings: image-only, caption-only, and image-description fusion.
- Normalize the image, description, and query embeddings separately with L2.
- Primary fusion: raw cosine score fusion with lambda=0.9, documented as a
  coefficient rather than a percentage contribution. Report both score ranges.
- Compute exact full-gallery scores/ranks for evaluation. The old union of two
  top-200 pools is an approximate retrieval implementation and must not be
  described as exact full-corpus fusion. It can be a separate approximation study.
- Preserve the full target rank for MRR; a target outside the returned top-100
  must not be assigned MRR=0 merely because the logger saved only 100 results.

Exact fusion can use q_t dot (lambda*v_i + (1-lambda)*t_i). Do not L2-normalize
the combined vector, because that would change the specified fusion formula.

### C. QVFS

- Evidence size K_c=50, independently of the number of logged/displayed results.
- Compute candidate-level df using these 50 candidates before fact selection.
- Select at most m=4 facts per candidate.
- Preserve the documented semantic, lexical, discriminative, and contradiction
  definitions and record their implementation version and coefficients.
- Fix and test the known `no` filtering/negation-scope failure cases before
  freezing the new run. Describe any remaining heuristic limitations explicitly.
- Do not change the matching definition or weights after seeing benchmark results.

### D. Candidate-Grounded Diagnosis And Suggestions

Gemma receives the rewritten query plus textual evidence for the 50 candidates:
rank, global description, and selected facts. It receives neither candidate-image
pixels nor the target image/ID/rank. Candidate photos are retained for the user
interface and qualitative visualization.

Full QVFS supplies at most 200 selected candidate-fact entries. Serialize each
selected fact once per candidate; avoid duplicating it across visual/positive
fact arrays. The fact's polarity may be a field, not a second copy of its text.

Use one joint diagnosis/refinement generation call, producing three suggestions.
Record actual prompt candidate count, fact count, input/output tokens, and latency.

### User Simulator And Stop Rule

Use `Qwen/Qwen2.5-VL-7B-Instruct` with the target image for feedback generation.
It sees the current query/state, system suggestions, and the same explicitly
defined candidate evidence interface for all variants. The existing interface
uses textual evidence from the top three candidates; candidate image pixels are
not passed to it. Keep this separate from the 50-candidate Gemma evidence count.

The simulator may accept, edit, combine, reject, add, or remove information
according to the frozen prompt. Its responses may differ across methods because
their suggestions differ. Do not reuse one method's feedback as if it were the
response to another method's suggestions.

The evaluator alone knows the target rank. Stop when the target first reaches
top-10 or after 10 refinements. Do not pass the rank or an oracle-selected
suggestion to either language model. A stop marker is not another inference call.

## Metrics And Accounting

- Primary metric: cumulative Success@10 through each turn, matching the
  stop-on-success interpretation used in ChatIR.
- Secondary metrics: pointwise Hit@10/20/50 and full-gallery MRR at each turn.
  For stopped sessions, retain their final query/rank as an absorbing state.
- If reporting cumulative Hit@20/50 or best-so-far MRR, label them explicitly;
  do not substitute them for pointwise metrics.
- Use a fixed complete target/query cohort. Do not select examples or samples
  based on observed interaction gains, early success, or final rank.
- Prespecify retry/failure handling and report attempted, completed, and failed
  episodes. Failures must not disappear from result denominators silently.
- Confidence intervals and paired comparisons resample target image IDs, not
  individual Flickr captions as if they were independent images.

## Generation And Runtime Logging

Recommended output limits: query rewriting/composition 128 tokens, joint
diagnosis/suggestions 512 tokens, user simulation 512 tokens; temperature=0.
Pin model revisions, library versions, precision, decoding options, and seed.
Input tokens are measured, not inferred from these output limits.

Profile the maximum prompt sizes and peak VRAM in the pilot before freezing an
input-context ceiling. Do not silently remove candidates or facts to fit memory.
If a ceiling cannot accommodate All Facts, revise and disclose the budget before
the full run, or label the alternative as a capped-facts baseline.

Record timings for rewrite, query embedding, retrieval, DB reads, fact scoring,
Gemma generation, and user simulation separately. Report warm end-to-end RAIR
latency separately from simulator latency and one-time model/gallery loading.

## Experiment Matrix

Under the official-caption protocol:

| Group | Runs | Notes |
|---|---:|---|
| Tracks A+B x two backbones x three retrieval settings | 12 | Same query/corpus manifests and frozen metadata version |
| Six QVFS variants on a fixed main setup | 5 additional | Reuse identical Full QVFS run from the main matrix |
| Lambda sensitivity | Separate | Select settings on development data; do not tune on final benchmark |
| Reproduced interactive baselines | Separate | Same target/gallery manifests and explicit shared simulator conditions |
| Optional Track C TIR controls | Separate | No interactive-baseline claims |

All Facts means every fact in the frozen indexed F_i, without the old hidden
6/4/3/2 prompt slices. If metadata has at most 12 facts per image, report that
construction bound. It is distinct from truncating an existing larger fact set.
The component-removal variants change one coefficient each and keep everything
else fixed. No-QVFS/All-Facts changes the selection policy, not the corpus.

Published baseline numbers with different simulators, query initialization, or
corpora are references rather than controlled reruns. Identical dataset names
or approximate corpus sizes alone do not establish comparability.

## Local Inventory And Remaining Gates

The current local inventory check found all 31,783 Flickr gallery image files and
all 2,064 VisDial targets under their VisualDialog_val2018 filename aliases.
`F:/MSCOCO/unlabeled2017` does not exist here. This does not inspect the server's
inventory and does not certify full VisDial 50K image/DB coverage.

Before starting replacement full runs:

1. Preserve the confirmed initial-query and model-input choices in the run config.
2. Prepare missing official-gallery images and consistent metadata/embeddings.
3. Separate query/gallery manifest loading in E3; add mandatory preflight checks.
4. Implement/version the scoring, All Facts, rank, logging, and failure-accounting corrections.
5. Pass unit checks and a small functional/memory/latency pilot.
6. Freeze configs, manifests, metadata hashes, code revision, and output directory.

The old experiment outputs remain unchanged and must not be relabeled as V2.
