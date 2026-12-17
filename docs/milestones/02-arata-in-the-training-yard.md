# Milestone 2: Arata in the training yard

The first build made of real art. The Shiromine training yard is modelled in Blender from its look reference and Arata, modelled from Face A, walks, runs and jumps in it under a third-person camera, at 60 frames a second on the RTX 4060.

This file is the acceptance list for the milestone and the rubric its judges use. It builds on `docs/milestones/01-a-lit-scene.md` and decision records `docs/adr/0001` to `0007`.

## What Zach decided on 2026-12-16

His verdict on milestone 1: its yard did not look like the look references, it was too little work to be worth viewing, and its colours, sphere rack and turning drum had nothing to do with the game. Each build he views is to be a much larger step, made of finished assets.

- **Milestone 1's yard was a renderer test and is not the game.** Its sphere rack and turning drum are test props. He does not view test scenes or placeholder geometry again. The overseer checks those.
- **This milestone's build is the real training yard with Arata in it.** The yard is matched to `refs/round-1/world-stronghold-yard.png` in the art repo.
- **He sees two things and no more:** one art check when the models are finished in Blender, and then the finished build.
- **Photo-scanned CC0 surface textures may be used** (Poly Haven, ambientCG). Every model is still made in Blender. Scanned models are not used.

## The references

Every brief for this milestone names these files by path. Shape, materials and colour come from the pictures. A builder does not invent a palette.

| Reference (in `../horimono-art/refs/round-1/`) | Sets the target for |
|---|---|
| `world-stronghold-yard.png` | The yard: buildings, court, gate, trees, the valley below, the sky, the morning light |
| `A_world-terraces-midday.png`, `world-valley-mouth.png` | The valley seen from the yard: terraces, river, village, hills |
| `A_hero-face.png` | Arata's head: face shape, skin, freckles, eyes, brows, hair |
| `hero-sheet-gi.png` | Arata's body and clothes: build, sleeveless ivory gi, indigo sash and trousers, leg wraps, split-toe shoes, sheathed katana |
| `hero-torso-bare.png` | Arata's skin and muscle under sun |
| `world-night.png` | The Obi and the yard's light at night |

The yard's colours, read from its reference: weathered cedar brown, blue-grey roof tile, white plaster, indigo cloth, warm packed earth, pale gravel, deep cedar green, bright terrace green, a clear blue sky with warm-edged cloud.

## Two stages

- **Stage A, the art.** Everything in "The art" below is made in the art repo. It ends with the art check going to Zach.
- **Stage B, the build.** The approved art goes into the engine. It ends with the build going to Zach.

The engine items that need no finished art (10 to 20) are built during stage A, on stand-in files that are never shown to Zach.

## What must be true

An item is done when its check has been run on the real output and the output kept.

### The art

Each asset has a Blender source file, its textures and an exported model in the art repo, under `world/shiromine/yard/` or `characters/arata/`. Sizes are real: a door a man walks through, a step he can climb.

1. **The training hall.** The long hall on the yard's north side: a raised plank veranda on timber sleepers, round cedar posts on stone bases, a dark timber frame with white plaster panels, lattice windows, deep eaves with exposed rafters and brackets, and a blue-grey tile roof with ridge and eave tiles modelled, not painted. Two indigo cloths hang from the eave and move in wind.
2. **The covered walk.** The post-and-beam shelter in the reference's foreground: plank floor, heavy round posts with pale wrapped bases, beams, rafters and tile roof.
3. **The wall and the gate.** A white plaster wall on a fitted stone base with a tile cap, closing the yard. A timber gate with its own tiled roof and two plank doors, standing open on the valley, with the stone threshold and the path beyond.
4. **The court.** About 35 by 25 metres of packed earth with scuffs and raked patches, a band of pale gravel around it, timber edging and the stone drain line.
5. **Props.** The wooden sword rack with practice swords and staves, the round straw target, and what else the reference shows on the veranda. At least 12 distinct props, none repeated more than three times in view.
6. **Trees.** The tall cedars at the yard's east edge and the wooded slope behind the hall, with real branch structure and needle clusters, built in Blender. They move in wind.
7. **The valley.** The view from the gate and over the wall: flooded terraces, the river, Kawabe as roofs at a distance, wooded hills, the mountain ranges and the white peak. It is modelled terrain that holds up from anywhere in the yard. Nobody walks there until milestone 4.
8. **The sky.** The Obi as a pale arc with structure a player can make out, at least one ship crossing it, and cloud that matches the reference's.
9. **Arata.** Built from an open-licensed human base, with its licence re-read and logged before use (the bible's hero pipeline), then sculpted to the references:
   - the head matches `A_hero-face.png` from the same angle and lens: face shape, brow, eyes, nose, mouth, jaw, ears;
   - skin with pores, freckles across the nose and cheeks, and colour variation, at 4K for the head;
   - eyes with a separate cornea, iris depth and wet edges, plus brows and lashes;
   - loose black hair with the low tie, as hair cards, with stray strands at the edge;
   - the body of `hero-sheet-gi.png`: lean and trained;
   - the clothes of that sheet, each a separate piece with real thickness, folds and weave;
   - the katana in its sheath at the left hip;
   - a skeleton with fingers, a jaw and eyes, weights that hold at the shoulder, elbow, hip and knee through every clip in item 10, and no cloth passing through the body.
10. **Clips.** Idle, walk, jog, run, a turn on the spot each way, starts and stops, and a jump in three parts (take-off, in the air, landing). They come from the open libraries logged in the art repo's `ASSETS.md` (Quaternius, CMU, 100STYLE), retargeted to Arata's skeleton and cleaned by hand: feet do not slide, hands do not pass through the sheath, and loops have no visible seam. Mixamo is not needed for this list.
11. **Surfaces.** Wood, plaster, tile, stone, earth, gravel and cloth use photo-scanned CC0 textures or textures made for this project. Each outside file is logged in `ASSETS.md` on the commit that adds it. No surface shows a visible repeat from the yard's walkable area.
12. **The art check.** One page for Zach, made only after both judges score Likeness 8 or more on it:
    - every asset rendered in Blender, in daylight set to match its reference, beside the part of the reference it was made from;
    - the assembled yard from the reference picture's own viewpoint, beside `world-stronghold-yard.png`;
    - Arata's head beside `A_hero-face.png` at the same angle, and his front, side and back beside `hero-sheet-gi.png`.

    Stage B's final assembly starts when Zach approves it, with whatever he changes.

### The engine

13. **Models and textures from files.** A decision record fixes the formats. Blender exports glTF. A cooker in `tools/` turns models and textures into the engine's binary files, with block-compressed textures and mipmaps, and fails on a missing texture, a missing named marker or a model over its triangle budget. The game loads the cooked yard from the art repo checked out as `../horimono-art`, or from `--art <folder>`.
14. **The public repo still stands alone.** With no art repo present, `python tools/build.py` builds and passes its checks on the milestone 1 test scene, which now runs only as `--scene test`. With the art present, `horimono` opens on the training yard. The test scene is never what a player sees first.
15. **A hook for the game each frame.** The game moves objects and changes material rows while running. The engine still names no game concept.
16. **Cut-out geometry in ray queries.** Needles, hair cards and cloth edges cast shadows and appear in reflections with their true outline.
17. **Skinned meshes.** A skinned mesh is posed on the graphics card, and its acceleration structure follows every frame: Arata's shadow and his reflection move with him, with no lag and no shadow of the rest pose.
18. **Animation.** A decision record picks the runtime. Clips are sampled and blended: idle, walk, jog and run by speed, turns, starts and stops, and the three-part jump. Movement on the ground comes from the clips' own root motion, so feet do not slide.
19. **Moving and colliding.** A decision record picks the physics library. Arata walks the whole yard: up the veranda steps, along the covered walk, through the gate to the threshold. He cannot pass through a wall, post, prop or tree, and cannot leave the yard. The left stick or W A S D moves him relative to the camera, a held button runs, and a press jumps. He starts moving within 100 ms of an input.
20. **Third-person camera.** It follows behind Arata, turns with the mouse or the right stick, and keeps walls and posts from coming between it and him. A held button brings it in to arm's length from his face and lets it orbit him, for the close look. The fly camera of milestone 1 stays on a key.
21. **Skin, eyes, hair and cloth.** Skin scatters light under the surface: ears and fingers glow against the sun and shadow edges on skin are soft and warm. Eyes have a wet highlight and depth. Hair has the long highlight of real hair. Cloth has a soft edge sheen. Each holds up in the close look, in sun and in shade.
22. **Bounced light.** Sunlight bounces once: the ceiling under the eaves is lit by the court, and the plaster takes colour from the earth. Sky light is fully traced. The two stand-ins the milestone 1 review found (a blocked sky ray still passing light, and a constant ambient on reflected surfaces) are gone.
23. **Air and distance.** The valley fades with distance the way it does in the reference, and the far ranges go blue. The sun, the sky colour and the cloud match the reference's morning at `--time` 7.5.
24. **Time of day.** The day and night cycle of milestone 1 works in the yard. At night the Obi and the hall's lanterns light it, and the night view's average brightness is at least 40/255.
25. **Reference cameras.** `--camera ref-yard` stands where the reference picture was taken, with its lens. `--camera ref-face`, `ref-front`, `ref-side` and `ref-back` frame Arata as `A_hero-face.png` and `hero-sheet-gi.png` do. `tools/side_by_side.py` captures each and writes it beside its reference as one picture.

### Checks

26. **Frame check.** `python tools/build.py --frame-check` keeps its seven milestone 1 views on the test scene. With the art present it also checks the five reference cameras and a night view of the yard against golden pictures kept in the art repo, at the same tolerances.
27. **Performance.** `python tools/perf.py`, with the art present, runs a set walk through the yard with Arata on screen and a close-look run, at 1920 x 1080 and 2560 x 1600, at hour 7.5 and hour 22, with `--render-scale auto`. On the RTX 4060 every run has an average frame time of at most 13.3 ms, a 99th percentile of at most 16.6 ms and no frame over 25 ms. Peak graphics memory is at most 6 GB.
28. **No validation messages**, as in milestone 1, on a run that walks the yard, jumps, uses the close look and resizes the window.
29. **The laptop.** Before the build goes to Zach, the overseer runs the Windows package on the laptop: the window self-test on its own screen, and the timed runs of item 27. This covers the laptop runs milestone 1 never had.

## Out of scope

Work on these now is work taken from the list above.

- Drawing the sword, attacks, enemies and anything else in milestone 3.
- Any character but Arata. The two recruits in the yard's reference are not built: the hero is judged before any other character starts.
- Tattoos, scars, armor and the on-body display.
- The inside of the hall. Its screens are shut.
- The rest of Shiromine and of the vale as places to walk. Streaming, saving and menus.
- Sound. The build is silent.
- Clips from Mixamo.

## Rubric

Two judges score the art check and then the build, each on their own, before either goes to Zach. Each category is out of ten. It goes to Zach when both judges give every scored category 8 or more.

Three standing rules: vivid, true-to-life colour is correct and is never marked down as too bright. How good it looks matters more than small faults. And Likeness is scored only from side-by-side pictures: a judge who cannot tell at a glance that the capture and the reference show the same place, or the same man, gives Likeness 5 or less.

| Category | What the judge does | A 10 looks like |
|---|---|---|
| Likeness | Opens each side-by-side picture from item 12 or item 25. Lists what differs in shape, material, colour and light. | The yard reads as the place in the reference and Arata as the man in Face A. Nothing in the picture is absent from the references without a reason in this list. |
| Look | Walks the yard at hour 7.5, midday, dusk and night. Uses the close look on Arata in sun and in shade. | It reads as real. Wood, plaster, tile, earth, skin, hair and cloth are told apart at a glance. Nothing shimmers, crawls, smears or repeats. |
| Feel | Walks, runs, turns and jumps with a gamepad and with the keyboard and mouse. | Arata answers at once, never slides and never snags. The camera never loses him or passes through a wall. |
| Performance | Runs `python tools/perf.py` and reads its summary. | Every number in item 27 is met with room to spare. |
| Stability | Runs the checks, resizes, minimises, toggles full screen, unplugs the gamepad, and tries to walk through and out of everything. | No crash, no hang, no validation message, no way out of the yard. |
| Foundation | Reads the code against the decision records. Cooks the art and builds from a clean clone, with and without the art repo. | The next milestone can add a sword, enemies and more places without rewriting how assets, animation or collision work. |
| Promise | Asks whether this makes them want to fight in this yard. | Yes, without reservation. |

At the art check, only Likeness and Look are scored, on the Blender pictures. Clarity and Sound are not scored at this milestone.
