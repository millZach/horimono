# 08. Look and Sound

## Settled

- The look is hyper-realistic. The game has to look very good.
- All models are made in Blender. Meshy is not used for models or animation.
- Photo-scanned CC0 surface textures (Poly Haven, ambientCG) may be used on those models. Scanned models are not used. Zach decided this on 2026-12-16.
- The hero starts with no tattoos, in a plain gi, with a basic sword. Tattoos, scars, armor and the exosuit are all visible on the body as they are earned.
- The tone is brutal but beautiful: blades maim and kill, and the world between fights is vivid and gorgeous.
- The in-game display lives on the hero's body. Each tattoo glows on the skin, dims as its reserve drains, and flickers when it is ready to overdraw. Only health and a small lock-on marker sit on the screen.
- Key scenes are voiced with ElevenLabs. Everything else is text.
- Image generation may be used for look references, character sheets and texture sources. ElevenLabs may be used for voice, sound effects and music. Both run under spending caps Zach sets per milestone.
- The round 1 look references are the target for the game's look. Zach approved them on 2026-12-16, with his choice of Arata's face and of the dragon and crane tattoo designs. They are in the private art repo under `refs/round-1/`, and its `README.md` lists the choices.

**Overseer's calls, open to veto:**

- Vivid, true-to-life colour, with no long near-black stretches.
- Changing time of day and weather.
- Look reference images go to Zach for approval before any modelling starts.
- The on-body display gets a mock-up for Zach to look at before it is coded.

Everything below this line is draft.

## The look in one paragraph (draft)

Real places, real materials, real light, and then one impossible thing: ink that glows under the skin. The world should look like the best photograph anyone ever took of a terraced valley, a cedar forest or a port at dusk, with a band of orbital ring across the sky. Nothing is stylized except the ink.

## Colour (draft)

- The world is saturated the way real places are in good light: wet green terraces, red lacquer, white plaster, deep blue shadow.
- It is never graded toward grey, sepia or ink-wash. This game has ink in its title and must not look like an ink painting.
- Nights are moonlit, lantern-lit and lit by the Obi. A player can always see the hero and the ground. There is a floor on how dark the picture gets, and it is measured.
- Interiors have a light source the player can point to.

## The one rule for glow (draft)

| Colour | Means |
|---|---|
| Cool: indigo, cyan, white | Living ink |
| Warm: ember, gold | A scar in use |

Nothing else in the game glows in those ranges without a reason. A player should be able to tell a Mukizu from a Kizuna across a valley at night by colour alone.

Each motif shifts the cool glow slightly so the five can be told apart on the body: dragon toward storm blue, tiger toward pale gold-white, koi toward white with a red core, crane toward silver, oni toward violet.

## The hero (draft)

- Built at film quality: skin that shows pores, sweat and flush, hair that moves, eyes that hold up in a close-up.
- The body is the game's main surface, so the upper body is often visible: bare arms in the gi, bare torso in training and in the ink hall.
- Every tattoo slot has three states that must each look right: bare skin, living tattoo, scar.
- Armor is built in layers so tattoos and scars show at the gaps: forearms, neck, the open back of a training gi.

## Tattoos (draft)

- The art grows out of traditional Japanese tattooing: bold outline, flat fields of colour, background of wind bars and water.
- A living tattoo looks like ink under skin in daylight. The glow is faint when idle and rises when the art is used.
- Draining shows as the glow retreating along the design, tail to head, so the player can read how much is left from the shape.
- Ready to overdraw, the tattoo flickers white along its outline.

## Scars (draft)

- A scar keeps the outline of the tattoo it was. The dragon is still a dragon, in raised, pale, ruined skin.
- A scar is ugly up close and striking at a distance. It must never look like a cosmetic.
- When a scar art fires, the scar splits with light like a cracked bowl mended with gold.

## The two orders (draft)

| | Mukizu | Kizuna |
|---|---|---|
| Palette | White, deep indigo, pale wood | Ash black, vermilion, burnt iron |
| Buildings | Temple carpentry kept perfect: white plaster, dark beams, raked gravel | A dead foundry made into a home: scaffolds, forge light, cloth awnings |
| Armor | Clean plates, lacquered, with nothing out of place | Mended, mismatched, marked with the names of the people it was burned for |
| Skin | Unbroken ink, shown as proof | Scars, shown as proof |

## The world (draft)

- **Shiromine Vale** sets the standard: flooded terraces reflecting the sky, cedar shade, a white peak, a temple on its shoulder.
- **First Age remains** look grown as much as built: pale, smooth, half-buried, with living ink still moving faintly in their seams.
- **Off-world things** look manufactured: hard edges, printed markings, colours nobody on Akitsu would choose.
- **The sky** always has the Obi in it.

## The on-body display (draft)

What is on the hero:

- Each tattoo's brightness is its reserve.
- The active arm and leg tattoos are brighter at the outline than the inactive ones.
- Suit heat shows as the thruster vents going from dark to red to white.
- Scar arts light the scar they come from.

What is on the screen:

- Health, as a thin line at the lower left.
- A small lock-on marker on the target, with the Zanshin brush mark beside it.
- Prompts when something can be finished, and the one plain warning during an overdraw.

Nothing else. The risk is that players cannot read their reserves mid-fight, which is why the display is mocked up and tested at milestone 5 before the game depends on it.

## Sound (draft)

- **Blades** are the lead instrument. Steel on steel, steel through cloth, and the hum and snap of a plasma edge each need to be unmistakable.
- **Ink** has a sound. Living ink is a low, clean tone that rises with the glow. A scar art is the same tone torn.
- **The overdraw** takes the world's sound away for the second the button is held, then gives all of it back at once.
- **Music** joins old instruments to new ones: taiko, shakuhachi and koto over low synthesized drones. It stays out of the way in exploration and commits in fights.
- **The world** is loud with real things: water on the terraces, cedar in wind, a ship coming down over the port.

## Voice (draft)

- Key scenes are voiced: ceremonies, duels with named characters, the offers to cross, deaths, the endings.
- Everything else is text with short voiced reactions.
- Warriors in the field wear masks over the lower face, as samurai armor has always had. This keeps lip sync to the scenes that matter, where faces are bare.
- The hero speaks. Arata and Towa each have one voice across all four origins.
