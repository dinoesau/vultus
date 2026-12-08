# Demo images

Pair for one-click "Load demo": same identity, different session/lighting.

| Slot | File | Source | License |
|---|---|---|---|
| A | `obama-a.jpg` | `President Barack Obama (square).jpg`, official Oval Office portrait Dec 6 2012 by Pete Souza, via Wikimedia Commons `Special:FilePath/President Barack Obama (square).jpg` | Public domain (work of the U.S. federal government) |
| B | `obama-b.jpg` | `Official portrait of Barack Obama.jpg`, official portrait Jan 13 2009 by Pete Souza, via Wikimedia Commons `Special:FilePath/Official portrait of Barack Obama.jpg` | CC-BY 3.0, attribution: Pete Souza / Obama-Biden Transition Project |

Normalization: center-crop to square + Lanczos resize to 1024x1024, JPEG q92.

- `obama-a.jpg`: 1024x1024, 237343 bytes, sha256 (procedencia) `0bf056708b516553b03b5ea29e4ce225270ef90736f00c088783d2ca5fd61812`
- `obama-b.jpg`: 1024x1024, 184716 bytes, sha256 (procedencia) `df05b7fb2dca973d15be6b09a12c37654c96b59f538f310702040d35c5053cae`

Lo exigible (magic `FF D8 FF`, 1024x1024, presupuesto 8 MiB) lo verifica
`src/components/demo-assets.test.ts`; los sha son identificadores de
procedencia, no gates.

Both pass `ImageBytes::parse` (magic `FF D8 FF`, well under `MAX_IMAGE_BYTES` 8 MiB).
Photo credit for slot B must stay visible wherever the demo is labeled.

# Demo result (pre-ejecutado #193)

One-click "Load demo" also paints the pre-executed result instantly: same 8
canonical pieces the CPU assemble (`build_personalized_glb` + `build_result_zip`)
produces, served as static assets. No job, no TTL, no backend.

Source: real executed job `bc741823-50ca-4ad4-920b-742edbce6f7a` (`done`).

| Piece | File | Bytes |
|---|---|---|
| UV A/B | `demo-uv-a.png` / `demo-uv-b.png` | 512x512 PNG, 291991 / 283507 |
| mesh A/B | `demo-mesh-a.glb` / `demo-mesh-b.glb` | glTF v2, total exacto, 745424 / 736940 |
| PBR A/B | `demo-pbr-a.png` / `demo-pbr-b.png` | 512x512 PNG, 291991 / 283507 |
| render A/B | `demo-render-a.png` / `demo-render-b.png` | 512x512 PNG, 205282 / 192841 |

Total ~3.0 MiB, under the 4 MiB budget.

Notes:

- `uv_*` and `pbr_*` share bytes (same sha): documented duplicate of skin
  (placeholder until real roughness/metalness), not an artifact to replicate.
- `render_*` are the frontal 512 renders (ADR-012), painted nowhere: only the
  UV panels + the 3D viewer paint; renders travel inside the client-built zip.
- Enforced (magic `glTF` v2 + exact total, magic `89 50 4E…`, 512x512,
  4 MiB budget) by `src/components/demo-assets.test.ts` + the
  `loadDemoResult` cases in `src/components/demo-loader.test.ts`.
