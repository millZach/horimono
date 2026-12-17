# Jolt does collision and physics

Undertow tested rays against its one map and had no bodies. Horimono needs a hero who walks on real floors, climbs steps and cannot pass through a post, and later needs rigid bodies, severed limbs and ragdolls. Jolt Physics is in the pinned vcpkg ports, is MIT-licensed, runs the same on both desktops and has a character controller made for this.

- **Static collision comes from the art.** The `col.` meshes of the export contract are cooked beside the picture meshes and become Jolt's static shapes. Nothing collides with picture geometry.
- **The hero is a virtual character:** a capsule moved by the game each fixed step, which slides along walls, climbs steps up to a set height and stays on slopes up to a set angle.
- **Physics steps at a fixed 60 a second,** apart from the frame rate, and the picture blends between the last two steps.
- **The engine wraps Jolt** behind its own small interface, so game code and tests name no Jolt type, and the wrapper has unit tests that need no graphics card.
- **Later uses** (rigid bodies, ragdolls, ray tests for combat) go through the same world. They are not built until a milestone needs them.
