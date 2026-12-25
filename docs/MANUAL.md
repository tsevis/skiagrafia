# Skiagrafia User Manual

*Version 0.6.0*

Skiagrafia turns photographs into layered, masked, vectorized artwork using
ML models that run entirely on your Mac. This manual walks through everything
from first launch to batch production.

---

## Contents

1. [Starting the App](#1-starting-the-app)
2. [First-Run Setup](#2-first-run-setup)
3. [Choosing a VLM Backend](#3-choosing-a-vlm-backend)
4. [Single Image Mode](#4-single-image-mode)
5. [Batch Mode](#5-batch-mode)
6. [Domain Guides](#6-domain-guides)
7. [Preferences Reference](#7-preferences-reference)
8. [Tips & Recipes](#8-tips--recipes)
9. [Command Line](#9-command-line)
10. [FAQ](#10-faq)

---

## 1. Starting the App

Always launch with the shell script — it sets the environment the ML stack
needs (offline mode, MPS fallback, cairo paths):

```bash
./run.sh
```

The window opens in **Single** mode. Switch between Single and Batch with
the **Single Image / Batch** control in the top bar. An about window opens at
each launch; close it with Continue or Escape. A log of everything the app does is
written to `~/.config/skiagrafia/skiagrafia.log`.

---

## 2. First-Run Setup

On a machine that already has the model library, the app starts silently and
is ready to use — nothing to do.

On a fresh install, a **First-run setup** window opens automatically a moment
after launch. It shows a checklist:

| Column | Meaning |
|--------|---------|
| Component | Weight file, source checkout, backend server, or Ollama model |
| Approx. size | Download size estimate |
| Status | ✓ ready · ✕ missing |

- **Download missing** — fetches all missing weights (GroundingDINO, SAM 2.1,
  VitMatte, Grounded-SAM-2 source) and, on the Ollama backend, pulls the
  missing required and recommended Ollama models (`qwen2.5vl:3b`,
  `gemma4:e4b`, `minicpm-v`, plus the models set in Preferences).
  A progress bar tracks each file.
- **Get Ollama…** — opens the Ollama download page if the server itself is
  not installed. Start it with `ollama serve`, then press **Recheck**.
- **Continue anyway** — closes the wizard; you can finish later from
  Preferences → Models → Download missing (weights only; it does not pull
  Ollama models).

Items marked *(optional)* (the fallback VLMs) improve quality but are not
required to run.

---

## 3. Choosing a VLM Backend

The "scan" step (identifying what's in the image) runs on a local
vision-language model. Three backends are supported — pick one in
**Preferences → Models → VLM backend**:

### Ollama (default)

- Runs at `http://localhost:11434`.
- Primary model **qwen2.5vl:3b** — fast and accurate for object listing.
- Falls back to **gemma4:e4b**, then **minicpm-v** when the primary result
  is weak; **gemma4:e4b** also ranks results as the text reasoner.
- Nothing to configure if Ollama is already running.

### llama.cpp server

- Runs at `http://localhost:8080`, speaks the OpenAI chat-completions API.
- Start it yourself with a **multimodal** model, for example:

  ```bash
  llama-server -hf Qwen/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M --port 8080 -c 8192
  ```

- One server = one loaded model. The loaded model answers every vision and
  text request; there is no fallback chain.
- Keep `-c 8192` (or similar) — the server's default context size can run
  Metal out of GPU memory during image processing.
- Qwen3-VL-8B is noticeably stronger than the 3B Ollama default — prefer
  this backend when you want the best labels and have the RAM.

### Local (managed by the app)

- Skiagrafia starts its own `llama-server` when it needs one, stops it after
  three minutes without use, and stops it when the app closes.
- Uses **Qwen3-VL-8B** first and **Gemma 4 12B** as fallback and reasoner
  (*Local primary* and *Local fallback / reasoner* in Preferences).
- Nothing is downloaded: `llama-server` must be installed, and the model
  files must already be in the Hugging Face cache.

Use **Test connection** in Preferences → Models to verify any backend.
Avoid running big models on two backends at the same time — they compete
for GPU memory.

---

## 4. Single Image Mode

The window has three panels: controls (left), canvas (center), layers (right).

### Step by step

1. **Load an image.** Drag it onto the drop zone or click to browse.
   JPEG, PNG, TIFF, BMP, and WebP are supported.

2. *(Optional)* **Load a domain guide** with the "Load guide" button if you
   have a TOML knowledge pack for this kind of image (see
   [Domain Guides](#6-domain-guides)).

3. **Say what you want** *(optional)*. Type it in plain words under **What
   should be selected?**, for example "All paper bags, exclude the car". The
   menu below it sets the quality: `fast` (binary alpha), `balanced` (soft
   edge per object) or `detailed` (full-resolution edges). **Find visible
   components** also looks for the parts of each object.

4. **Scan objects.** The VLM proposes labels for the main objects. Detected boxes
   appear on the canvas (semi-transparent, 40% opacity by default) with a
   confidence heatmap. Boxes covering the same object are deduplicated
   automatically.

5. **Review the labels.**
   - Remove wrong labels with their ✕ button.
   - Add labels the model missed — type the name; the pipeline will find it
     with GroundingDINO even if the scan didn't.
   - You can also draw a **manual box** on the canvas for stubborn objects.

6. **Choose the destination and the output.** *Choose Destination Folder…*
   sets where finished work goes; it is the same setting as in Preferences →
   General. Tick **Structural SVG**, **Bitmap (TIFF alpha)** or both. The
   *Corner*, *Speckle* and *Length* sliders trade vector smoothness for
   fidelity. Detection thresholds are in Preferences → Pipeline.

7. **Process image.** The 10-step pipeline runs: detection → segmentation →
   child parts → alpha matting → vectorization. Progress appears in the
   status area.

8. **Inspect layers** in the right panel. Each parent object and its parts
   are separate layers. Above the canvas, switch between **Original**,
   **Masks**, **Alpha**, **Vectors** and **Composite**.

9. **Correct a layer.** Select it to rename it, refine its edge (*Apply name
   and edge edits*), **Re-segment** it or **Delete** it. The files of the run
   are rewritten to match.

10. **Export** — SVG (layered vectors), TIFF (per-layer RGBA with alpha),
   plus one `all-objects` RGBA TIFF containing the union of every accepted
   object and no background. PNG and PDF remain available from Export.

---

## 5. Batch Mode

Batch mode is a six-step wizard for processing whole folders. The sidebar
tracks your position; the bottom bar shows status and progress.

1. **Import** — drop or select a folder of images, and choose the destination
   folder. Select a saved run to
   restore its request, guide, and settings into a new editable batch; the
   required Interrogate and Triage review is performed again before output.
   **Resume selected batch** appears only for an interrupted GUI batch whose
   `run.json`, interrogation, Triage, frozen processing manifest, source
   paths, guide copy, and `state.db` all still agree. It continues that exact
   run without reprocessing completed images. A legacy or inconsistent
   `state.db` is deliberately not offered as resumable.

2. **Configure** — output mode (vector, bitmap, or both), recursion depth for
   child parts, VTracer quality, interrogation profile, fallback mode,
   preferred VLM and text reasoner. **Selection Request** says in plain words
   what to select or leave out in every image. You can create a quick domain guide here
   or attach an existing one.

3. **Interrogate** — the VLM scans every image and builds a live tag cloud
   of detected labels. Blue tags are parents, green are children.

4. **Triage** — *mandatory human gate.* Review the aggregated labels and
   confirm exactly which objects the batch should extract. A label can also
   be skipped for a specific input without rejecting it from the whole batch;
   these per-image exceptions are saved in `triage.json`. Nothing is processed
   until you approve.

5. **Progress** — the same durable `BatchRunner` used for resume processes
   the frozen inputs with per-image thumbnails (they fill in while the batch
   is already running), throughput (images/min), and
   ETA. On macOS it uses one warm model worker to avoid competing GPU replicas.

6. **Output** — summary, foreground `all-objects` TIFF count, and direct SVG
   or TIFF bundle export to a chosen folder. Retry runs only the images that
   failed in the preceding pass; completed outputs and their summary remain.

Templates: any batch configuration can be saved as a reusable template
(managed in Preferences → Templates).

---

## 6. Domain Guides

A domain guide is a small TOML "knowledge pack" that teaches the scanner
what to expect in a specific image domain (e.g., vintage electronics, Greek
pottery, sneakers).

Edit guides in **Preferences → Domain Guides**:

- **Domain** — name and description injected into every scan prompt.
- **Objects** — per object: canonical name, aliases, detector phrases
  (what GroundingDINO is asked to find), and child parts.
- **Batch defaults** — preferred VLM, tiling on/off, fallback chain.
- `closed_vocabulary = true` under `[domain]` in the TOML makes the listed
  objects the only ones a model may propose. Anything else is refused and
  named in the log.
- The TOML preview updates live; guides are stored wherever you save them
  (batch folders get `skiagrafia_guide.toml`).

When a guide is loaded, scans are *guided*: exemplar object families are fed
to the VLM, unknown-term fallbacks map to your canonical names, and known
child parts skip redundant VLM queries.

---

## 7. Preferences Reference

`Preferences` (⌘,) — six tabs. Settings live in
`~/.config/skiagrafia/preferences.json`.

| Tab | Key settings |
|-----|--------------|
| **General** | Output directory, startup mode, session save, notifications |
| **Models** | VLM backend (local / ollama / llamacpp), server URLs, primary/fallback/reasoner models, connection test, model library directory, installed-model list, Download missing |
| **Pipeline** | Segmentation (`auto` / `mlx-sam3` / `sam2`), output quality, preserve fine paths, SAM box/text thresholds, VTracer corner/speckle/length, bilateral filter, CPU workers, interrogation profile (`fast` / `balanced` / `deep`), fallback mode, tiled fallback |
| **Appearance** | Theme, scan preview boxes/labels/heatmap and opacities, canvas background, mask overlay opacity, vector overlay colour |
| **Templates** | Saved batch templates |
| **Domain Guides** | Guide editor with live TOML preview |

Three mask options have no control in the window. Set them in
`preferences.json` while the app is closed:

| Key | Default | Effect |
|-----|---------|--------|
| `solid_masks` | `true` | Fills small holes, edge notches and shallow pockets |
| `refine_edges` | `true` | Redraws each object's edge with BiRefNet; skipped if its folder is not in the model library |
| `verify_objects` | `false` | Asks the VLM whether each detection is the object itself, not a picture of it. Slower: one question per detection |

Interrogation profiles:

- **fast** — one pass, no reasoner, 1 child query. Best for large batches of
  similar images.
- **balanced** — escalates only when confidence is low. Default.
- **deep** — always runs every stage including the reasoner. Best for complex
  scenes and unfamiliar domains.

---

## 8. Tips & Recipes

- **Weak labels?** Switch the backend to llama.cpp with Qwen3-VL-8B, or set
  the profile to `deep`, or write a small domain guide — in that order of
  effort.
- **Missed small objects?** Keep *tiled fallback* enabled; the image is
  re-scanned in quadrants when the full-frame scan is weak.
- **Object detected but mask covers only part of it?** Draw a manual box —
  manual boxes use SAM's multi-mask output and pick the fullest mask.
- **Soft edges (hair, fur, glass)?** That's VitMatte's job — it runs
  automatically; export TIFF to get the soft alpha.
- **Batch throughput** — on a Mac a batch always uses one worker, whatever
  *Max CPU workers* says: copies of the models would compete for one GPU.
- **GPU memory pressure** — `ollama ps` shows what Ollama holds resident;
  models auto-unload after a few minutes of idle.

---

## 9. Command Line

The batch pipeline also runs without a window, for folders too large to sit
in front of:

```bash
skiagrafia PAGES --output OUT --limit 3     # rehearse on three images first
skiagrafia PAGES --output OUT --detach      # then the whole folder
```

- Without `--labels a,b`, the VLM is asked what is in each image. There is
  no Triage step here, so rehearse with `--limit` first.
- `--guide g.toml` applies a domain guide.
- Running the same command again continues where it stopped: finished images
  are skipped.
- `--detach` keeps the run going after the Terminal window closes.

The [README](../README.md#command-line) lists every option and exit code.

---

## 10. FAQ

**Does anything leave my machine?**
Images are not sent anywhere: inference runs on local models, unless an
Ollama cloud model tag (such as one ending in `-cloud`) is typed into an
editable model field; Ollama forwards those requests to its servers.
`run.sh` sets `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, and the app
(`main.py`) and the `skiagrafia` command line set them unless they are
already defined, so `transformers` does not contact Hugging Face.
Otherwise network use is the model downloads and pulls of the setup wizard
and Preferences → Models → Download missing.

**Where do outputs go?**
Single mode: the output directory set in Preferences → General
(default `~/Desktop/skiagrafia_out`). Batch mode: `<output>/<batch_id>/`.
Files are sorted by format, in `svg/` and `tiff/`.

**Can I use my own model names?**
Yes, for two fields: *Ollama model name* and *Ollama text reasoner* in the
Models tab accept any typed Ollama model tag. *Ollama fallback VLM* and the
*Local primary* / *Local fallback / reasoner* pickers are fixed lists.
Your choices are kept across upgrades. Three old defaults are replaced once,
the first time a preferences file from an earlier version loads: `moondream` as the Ollama model name (becomes
`qwen2.5vl:3b`), `minicpm-v` as the Ollama fallback VLM and `qwen3.5` as the
text reasoner (both become `gemma4:e4b`).

**What happened to Moondream?**
It was the old default and is still in the model lists. It works as a
fallback VLM, a batch choice or the Ollama model name. An old saved
`moondream` model name is replaced by `qwen2.5vl:3b` (the default since
0.3.x) once, when a preferences file from an earlier version first loads.

**The setup wizard opened but I already have the models.**
Point *Model library directory* (Preferences → Models) at your existing
library and press Recheck in the wizard.

**Can I script the pipeline without the GUI?**
Yes — for a folder, use the [command line](#9-command-line). For Python, see
the API Reference section of the [README](../README.md).
