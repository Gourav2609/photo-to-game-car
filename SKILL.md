---
name: photo-to-game-car
description: Turn one photo (or picture) of a car into a light, game-ready 3D car for a browser game. Uses Tripo through its MCP server to make the model in separate parts and colour it, then Blender scripts to find the four wheels and give them pivots, cut the model to a triangle budget, bake its detail into pictures, and export a small glb that three.js can drive. Optional kits rebuild the wheels by code, clean the paint, add your own decals, and score how close the result is to the photo. Use when someone wants a car (F1, race car, kart, road car) from a picture into a three.js / web game, or says "photo to game car", "Tripo car into my game", "make this car game-ready".
---

# Photo to game car

One photo in, one game car out: a glb with five parts (`body`, `wheel_FL`, `wheel_FR`, `wheel_RL`, `wheel_RR`), each wheel's origin at its centre, real metres, nose toward +Z, under ~35k triangles and a few MB.

What one real run looked like (an F1 car, Nov 2026): Tripo made 95 separate parts and 4,783,910 triangles (115.7 MB) in about 4 minutes; the game version was 33,608 triangles and 3.46 MB.

## What you need

- A Tripo account, with Tripo's MCP server (`https://msapi.tripo3d.ai/mcp`) connected to your agent and signed in. The README has the set-up for Claude Code, Codex and Cursor. Tripo steps use your credits. The steps below name Tripo's MCP tools (`tripo_image_to_model` and so on); some agents show them with a prefix such as the server name.
- A way to run shell commands. Steps 6 and 7 run Blender, Python and a small web server.
- Blender 4.2 or newer, run from the command line (`blender -b -P ...`). On a Mac: `/Applications/Blender.app/Contents/MacOS/Blender`.
- Python 3 with Pillow (for `scripts/glb_webp.py` and the kits); numpy and scipy for the paint kit; OpenCV for the photo-match kit.
- A photo you have the right to use. A 3/4 view from the front and slightly above, whole car in frame, plain background, works best.

## Steps

### 1. Ask before spending

Tell the user which Tripo steps you will run and that they use credits; the MCP server cannot check the balance or the price. Prices change: point them to Tripo's own pricing. Get a yes.

### 2. Upload the photo

`tripo_create_image_upload_grant` with the exact byte size and type, then PUT the file to the returned `upload_url` with exactly the returned `required_headers` (curl `-T`). Never print the URL, headers or key. Keep the `object_key`.

### 3. Model in parts (shape only)

`tripo_image_to_model` with:
- `family: "hd"`, `model_version: "v3.1-20260211"`, `geometry_quality: "detailed"`
- `generate_parts: true`, `segmentation_granularity: "detailed"`
- `texture: false` (Tripo makes parts without colour; colour comes in step 4)
- `image_key`: the object_key from step 2; a fresh `idempotency_key`

Poll `tripo_get_model_task` until it succeeds, then take `model_ids[0]`. Separate parts matter: the wheels come out as their own pieces, which is how step 6 finds them.

**No photo?** Start from a description instead: `tripo_text_to_model` with the same settings (`family: "hd"`, `model_version: "v3.1-20260211"`, `geometry_quality: "detailed"`, `generate_parts: true`, `segmentation_granularity: "detailed"`, `texture: false`) and a `prompt_text` that names the four separate wheels and says "no logos, no text". Then colour it in step 4 with `prompt_text` (paint, stripes, carbon parts) instead of the photo.

### 4. Colour (a textured twin of the same model)

`tripo_texture_model` with `source_model_id` = the parts model, `image_key` = the same photo, `texture_quality: "detailed"`, `delight: true` (removes the photo's own lighting). Poll as before. The result has the same shape and position as the parts model, so its colours can be baked onto the light version.

### 5. Download both

`tripo_get_model_asset` gives a short-lived `model_url` for each. Download to `out/parts.glb` and `out/colour.glb`. If Blender fails to import a file that uses `EXT_meshopt_compression`, decompress it first: `npx @gltf-transform/cli copy in.glb out.glb`.

### 6. Make the game car

```bash
sh scripts/guard.sh 10 out/make.log blender -b --python-exit-code 1 -P scripts/make_game_car.py -- out/parts.glb out/car.glb out/colour.glb
```
`guard.sh` stops Blender above 10 GB or when the Mac runs low on memory (macOS only; elsewhere run Blender directly and watch memory). Settings are environment variables listed at the top of the script: `WHEELBASE` (default 3.6 m), `BODY_TRIS` (24000), `WHEEL_TRIS` (2400), `BODY_TEX` (4096), `TURN` (if the car is found sideways), `PROOF=out/proof` for check pictures.

Read the log: it must say `wheels found:` with four groups. If it found fewer, the model is not a parts model or the car is sideways (`TURN=90`).

### 7. Check it

Serve the repo folder (`python3 -m http.server`) and open `viewer/index.html?file=../out/car.glb`. Every line should be green: long side along Z, on the ground, front wheels toward +Z, each wheel's pivot at its centre, triangle count. Move the speed and steering sliders: wheels must roll and the front pair steer without wobbling. Look at `out/proof/steer.png` too.

### 8. Optional kits (in `kit/`)

- `kit/wheels`: replace Tripo's wheels with wheels built by code. Do this when the wheels look soft or lumpy up close, which is common.
- `kit/paint`: turn blotchy baked paint into clean flat colours and add your own sponsor names and number as decals.
- `kit/match`: find the photo's camera, render your car from it, and score how close it is (silhouette overlap and colour difference). Use it to judge each change with a number, not by eye.
- `kit/threejs/game-car.js`: drop the car into a three.js game; it rolls the wheels from your physics speed and steers the front pair.

Each kit's script has its own usage notes at the top.

## Things that went wrong before (so you don't repeat them)

- Cutting a 4.8M-triangle model straight down without baking makes crumpled, faceted panels. Always bake normals from the full model.
- Tripo's parts are big chunks, so colouring by part gives one flat colour. Colour from the textured twin instead.
- Packing the picture layout of a mesh over ~60k triangles took 12-17 GB. The script skips careful packing above that.
- An 8K bake peaked at about 13 GB. Bake at 4K; enlarge or composite afterwards if you need more.
- Blender bakes into the picture node that is ACTIVE in the material. If the bake looks empty, that is usually why.
- `kit/paint/clean_paint.py` suits a picture made of a few big pieces. When the colour picture is thousands of tiny pieces (a car with many small parts), its smoothing vote merges them and paints neighbouring colours across panels. Render the car with and without the cleaned paint and keep whichever looks better; on a fine layout that is usually the original.
- Tyres: `make_game_car.py` paints the tyre parts rubber black before baking (`TYRE_COLOUR`, `keep` = Tripo's own grey). In the studio they still look grey if the lights are too strong; `studio_render.py` renders one stop darker by default (`EXPOSURE`).
- Lettering and logos from the photo come out as smears. Use `kit/paint` decals for anything that must be readable.
- If you start from someone else's photo of a branded car, the result carries their logos and livery. Check you may use them before publishing.
