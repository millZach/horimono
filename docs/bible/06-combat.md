# 06. Combat

## Settled

- The core is fast combo action: launchers, air combos and style ranks, with thrusters and plasma making it wild.
- There are four weapon styles: katana, twin blades, great blade and polearm. The slice builds the katana.
- Enemies shoot and the hero deflects. Guns exist and the orders scorn them. Blades deflect bolts, and thrusters and ink close the distance. The hero gets a few ranged tools such as thrown blades and ink techniques, never a rifle.
- Ordinary hits leave blood and visible wounds. Finishing blows can sever limbs and heads at pre-cut points on enemy models.
- The full game has four kinds of enemy: sworn warriors, ronin and bandits and militia, war machines and drones, and ink-warped beasts.
- Upgraded suit flight leads to aerial battles in the last third of the game.
- Three difficulty settings. Dying returns the hero to the last shrine.

**Overseer's calls, open to veto:** a third-person camera with lock-on, gamepad first with keyboard and mouse supported, and 60 frames a second on an RTX 4060.

Everything below this line is draft.

## What a fight should feel like (draft)

The hero is faster than everything around them and has to stay that way. A good fight is a chain: deflect, launch, follow into the air, spend an ink art, land on the next enemy, finish. The player is always choosing what to hit next, never waiting for a turn.

Three things keep it readable at speed.

1. Every enemy attack has a clear wind-up and one of three tells: a strike to deflect, a heavy blow to dodge, or a bolt to deflect or outrun.
2. The hero's own state is on the hero's body, not in a corner of the screen.
3. The camera keeps the locked target and the hero's upper body in frame, including in the air.

## The hero's verbs (draft)

| Verb | What it does |
|---|---|
| Light attack | Fast strings. Starts and extends combos. |
| Heavy attack | Slower, wider, breaks guards. Held, it launches. |
| Jump | Also starts air combos after a launch. With the harness, a second press dashes or hops. |
| Dodge | A quick step with a moment of safety at the start. |
| Deflect | A timed guard. Turns a blade aside or sends a bolt back. Perfect timing staggers the attacker. |
| Lock on | Fixes the camera and attacks on one target. Flick to change target. |
| Arm art | The tattoo on the arm: an attack. |
| Leg art | The tattoo on the leg: a movement. |
| Back art | The tattoo on the back: the great art. |
| Finisher | Offered when an enemy is staggered or nearly dead. Ends them, with severing where the model allows. |

With two arms and two legs inked, the player chooses which of each pair is active through a quick switch. The on-body glow shows which.

## Controls (draft)

Gamepad layout, named for an Xbox-style pad. Keyboard and mouse get an equivalent.

| Input | Action |
|---|---|
| X | Light attack |
| Y | Heavy attack, hold to launch |
| A | Jump, press again for harness hop or air dash |
| B | Dodge |
| Left bumper | Deflect |
| Left trigger | Thrusters, once the harness is earned |
| Right bumper | Arm art |
| Right trigger | Leg art |
| Right bumper and right trigger together | Back art |
| Right stick click | Lock on |
| D-pad | Switch active arm or leg tattoo, use a tool |
| Y and B together | Finisher, when offered |

Overdraw has no button of its own. It is holding an art button when that tattoo is empty. See [05-systems.md](05-systems.md).

## Combos and style (draft)

- Each weapon style has light strings, heavy enders, a launcher, air strings and a slam back to the ground.
- Teachers add to these: new branches, cancels from one string into another, and ways to carry a combo from one enemy to the next.
- Zanshin is the style rank. It rises with variety and clean play and is shown as a short brush-stroke mark near the lock-on, growing from a single stroke to a full character.
- High Zanshin refills ink in the fight. This is the reason to fight with style and not only to win.

## The four weapon styles (draft)

| Style | Origin | Speed | Reach | Character |
|---|---|---|---|---|
| Katana | Temple Ward | Fast | Medium | The balanced style. The best deflects, the cleanest finishers. |
| Polearm | House Heir | Medium | Long | Sweeps and thrusts that control a crowd and keep the hero just out of reach. |
| Great blade | Dry-Town Survivor | Slow | Long | Huge arcs with weight behind them. Breaks guards and armor, shrugs off light hits mid-swing. |
| Twin blades | Pit Duelist | Very fast | Short | Relentless strings and the best air game. Low damage per hit, built for Zanshin. |

Each style needs its own full animation set, roughly a hundred clips or more. This is the largest content cost in the game. See the risks in [09-production.md](09-production.md).

## Deflecting bolts (draft)

- A bolt deflected with ordinary timing is knocked away harmlessly.
- A bolt deflected with perfect timing goes back to the shooter.
- A plasma-edged blade widens the timing. A full plasma blade sends every deflected bolt back.
- Gunmen are therefore a resource for a skilled player and a real threat to a careless one. A firing line at range forces the hero to close fast, which is what the leg arts and thrusters are for.

## Enemies (draft)

The four kinds are settled. The roster is draft.

### Sworn warriors

Bearers of the rival order and its allies. They have the hero's own tools and are fought as duels, even when there are three of them.

| Type | What makes it different |
|---|---|
| Initiate | One tattoo, one art. A test of basics. |
| Bearer | Two or three arts, deflects the hero's strings, punishes repetition. |
| Mukizu Keeper | Clean and patient. Refills ink by deflecting the hero. Never overdraws. |
| Kizuna Brand | Scar arts. Hits far harder than expected and visibly spends health to do it. Becomes more dangerous as the fight goes on, then fades. |
| Suited warrior | A bearer in a flight frame or ō-yoroi. The aerial duel. |

A Kizuna enemy near death may overdraw. The player sees the tattoo flicker and has about a second to stop it or get clear.

### Ronin, bandits and militia

The crowds. Individually weak, they exist to be launched, juggled and chained through.

| Type | Role |
|---|---|
| Blade | Rushes in. The basic combo target. |
| Spear | Keeps distance, interrupts combos from outside reach. |
| Shield | Blocks the front. Needs a guard break or a flank. |
| Gunner | Fires from range. Deflect or close. |
| Captain | A ronin with real training and sometimes a stolen tattoo. A small duel inside a brawl. |

### War machines and drones

First Age guardians and off-world hardware. They do not flinch, bleed or tire, which changes the rhythm.

| Type | Role |
|---|---|
| Gun drone | A flying firing point. Deflect its bolts back or reach it in the air. |
| Guardian | A human-sized First Age sentinel with a blade arm and a gun arm. |
| Walker | A two-legged heavy machine. Has armor plates to break and a weak point to reach. A boss early on, an elite later. |
| Swarm | Many tiny drones that act as one body. Beaten with wide arts, not strings. |

### Ink-warped beasts

Animals changed by ink leaking from dying engines and pooling in wild places. Hunts and bosses.

| Type | Role |
|---|---|
| Warped boar | Charges. The first beast, and the slice's. |
| Warped wolves | A pack that circles and takes turns. |
| Warped crane | An aerial beast, for the flight frame. |
| The Deep Ones | Things in Funeyama that were never animals to begin with. |

Each beast needs its own rig and animation set, so the roster stays small and each one is used well.

## Finishers and wounds (draft)

- Hits leave cuts and blood on the enemy where the blade landed.
- A staggered or nearly dead enemy can be finished. Finishers are short, fast and do not take the camera away for long.
- Human enemy models are built with pre-cut points at the neck, shoulders, elbows, wrists, hips and knees. A finisher severs at one of them, chosen by the strike.
- Machines come apart at their joints by the same rule.
- Beasts are not dismembered. They take deep visible wounds.
- The hero is never dismembered. The hero's permanent marks are scars from the ink, and nothing else.

## Aerial battles (draft)

Three stages, matching the suit ladder.

| Stage | What air combat is |
|---|---|
| Before the harness | Launch an enemy, jump after them, short air string, slam down. |
| Thruster harness | Air dashes extend strings and move the hero between airborne enemies. Still starts and ends on the ground. |
| Flight frame and ō-yoroi | True flight. Fights begin in the air and can stay there: suited warriors, gun drones, warped cranes and walkers attacked from above. Heat is the limit. |

Aerial combat uses the same verbs as ground combat. Lock-on, deflect, light and heavy all work the same way with no ground under them. The player should never feel they have changed game.

## Bosses (draft)

One major boss per chapter, each teaching or testing one idea.

| Chapter | Boss | Tests |
|---|---|---|
| 1 | The rival recruit, in the trial | Basics with steel only |
| 2 | A rival-order captain who withdraws | Deflecting an enemy who uses arts |
| 3 | A walker, fought in borrowed armor | The suit, and what the late game will be |
| 7 | The duel in the broken Accord hall | Everything learned in Act II, with no room to move |
| 10 | The fallen stronghold's champion | A full aerial duel |
| 12 | The leader at the spring | The player's whole build against its opposite |
