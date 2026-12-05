# photo-to-game-car

One photo of a car in, one light game car out, ready for a three.js (or any glTF) game.

Built for [Browser GP](https://f1.honkpop.com), a free F1 game that runs in the browser, where it turned a single photo into a raceable car:

![The F1 car made from one photo, in a studio render](docs/f1-three-quarter.jpg)

The finished F1 car: Tripo's model in parts, plus wheels and suspension built by code (`kit/wheels`) and paint matched to the photo. The game version made by `scripts/make_game_car.py` is lighter; its numbers are in the table below.

| | |
|---|---|
| ![Front](docs/f1-front.jpg) | ![Rear](docs/f1-rear.jpg) |

![Top](docs/f1-top.jpg)

| Step | Result |
|---|---|
| Tripo, "Generate in Parts" from one photo | 95 separate parts, 4,783,910 triangles, 115.7 MB, about 4 minutes |
| This repo: find the wheels, cut, bake, shrink (about 6 minutes in Blender, under 7.5 GB of memory) | 33,608 triangles, 3.46 MB, wheels that roll and steer |

A second test started from a text description instead of a photo: a GT race car. Tripo made it in 92 parts (1,916,428 triangles); this repo turned it into a 33,537-triangle, 3.42 MB game car.

![Tripo's model of the GT car, each separate part in its own colour](docs/gt-tripo-parts.jpg)

![The finished game car in the studio render: front, side, rear and a wheel close-up](docs/gt-studio.jpg)

## Use it with a coding agent

This is an agent skill: [SKILL.md](SKILL.md) is a plain instruction file, and the work is done by the scripts in this repo. Any coding agent that can run shell commands and connect to Tripo's MCP server should be able to follow it, for example Claude Code, Codex or Cursor. It was built and tested with Claude Code. The Codex and Cursor set-up lines below follow the usual way each adds a remote MCP server; they have not been tried with this repo, so check your agent's own docs if one fails.

Point your agent at this repo and say what you want:

> Read SKILL.md in this repo and turn `my-car.jpg` into a game car for my three.js game.

SKILL.md walks the agent through every step: uploading the photo to Tripo through Tripo's MCP server, making the model in parts and colouring it, downloading both, running the Blender scripts, and checking the result.

To have it as a skill in every project, copy this folder into your agent's skills folder:

| Agent | Skills folder |
|---|---|
| Claude Code | `~/.claude/skills/photo-to-game-car` |
| Codex | `~/.agents/skills/photo-to-game-car` |
| Cursor | `~/.agents/skills/photo-to-game-car` (Cursor also reads `~/.claude/skills`) |
| Others | wherever your agent loads `SKILL.md` folders from, or just ask it to read SKILL.md |

### Connect Tripo

The Tripo steps go through Tripo's MCP server, `https://msapi.tripo3d.ai/mcp`. You sign in to your Tripo account the first time, and the steps use your credits.

| Agent | Set-up |
|---|---|
| Claude Code | `claude mcp add --transport http tripo https://msapi.tripo3d.ai/mcp`, then sign in from `/mcp` |
| Codex (CLI, IDE extension and app share one config) | `codex mcp add tripo --url https://msapi.tripo3d.ai/mcp`, then `codex mcp login tripo` |
| Cursor | add `{"mcpServers": {"tripo": {"url": "https://msapi.tripo3d.ai/mcp"}}}` to `~/.cursor/mcp.json`, then sign in from Cursor's MCP settings |
| Others | add a remote (streamable HTTP) MCP server with that address and sign in with OAuth |

## What's inside

| Path | What it does |
|---|---|
| `scripts/make_game_car.py` | Blender. Finds the four wheels among the parts and gives each its own pivot, turns the car to face forward, scales it to a real wheelbase, cuts it to a triangle budget, bakes the full model's detail and colours into pictures, and exports one small glb |
| `scripts/studio_render.py` | Blender. Showcase stills and a turntable in a studio (free Poly Haven light, CC0) |
| `kit/wheels/` | Wheels and tyres built by code (an invented tyre brand), and a script that swaps them onto your car |
| `kit/paint/` | Cleans blotchy baked paint into flat colours, and adds your own sponsor names and race number as decals |
| `kit/match/` | Finds the camera that took your photo, renders your car from it, and scores how close it is |
| `kit/threejs/game-car.js` | Drop-in loader for three.js: rolls the wheels from your physics speed and steers the front pair |
| `kit/rig/car_parts.py` | Blender. For a car generated as ONE fused mesh: keeps the generator's own colours, cuts its own wheels out as four parts with true round treads, and thins body and wheels to a game's triangle count |
| `kit/paint/glass_panes.py` | Blender. Turns painted-on windows into see-through glass panes with a seal, found from the car's own colours and shape and cut cleanly into the mesh |
| `kit/rig/rig_car.py` + `kit/threejs/rigged-car.js` | Solid axles, coil springs and dampers built by code, an optional cabin behind the glass, and the three.js code that moves them from your physics |
| `drive/` | A driveable test page (three.js + Rapier): suspension, steering, bumps, and checks that run in node |
| `viewer/index.html` | Drop a car file in to check it: right way round, on the ground, pivots centred, triangle count; sliders for speed and steering |
| `scripts/guard.sh` | Stops a Blender job that uses too much memory (macOS) |
| `scripts/glb_webp.py` | Shrinks the pictures inside a glb to WebP |

## You need

- A [Tripo](https://tripo.pxf.io/9VkQVY?p.invite_code=W5YZ8N) account, with its MCP server connected to your agent (see Connect Tripo above). The Tripo steps use your credits.
- Blender 4.2 or newer.
- Python 3 with Pillow, numpy and scipy (and OpenCV for `kit/match`).
- A photo you have the right to use.

## Without an agent

```bash
blender -b --python-exit-code 1 -P scripts/make_game_car.py -- parts.glb out/car.glb colour.glb
python3 -m http.server   # then open viewer/index.html?file=../out/car.glb
```
Every script has its settings and usage written at the top.

## Licence

MIT. Fonts in `kit/fonts/` are under the SIL Open Font License (see each folder's OFL.txt).
