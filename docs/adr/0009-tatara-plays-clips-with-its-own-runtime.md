# Tatara plays animation clips with its own small runtime

Undertow moved its characters with code alone and read no clips. Horimono's combat needs several hundred clips, blended, with movement over the ground taken from the clips themselves. The usual library for this, ozz-animation, is not among the ports at the pinned vcpkg baseline, and what milestone 2 needs is small: sample a clip, blend a few clips by weight, cross-fade between states, and move the character by the clip's root.

- **Clips are cooked.** `tatara-cook` reads a clip file of the export contract and writes the skeleton's joint tracks sampled at 30 frames a second, with the `root` joint's movement kept apart from the pose.
- **The runtime is Tatara's own:** sample a clip at a time, blend poses by weight (rotations by the shortest arc), build model-space joint matrices, and report the root's movement for the frame so the game can move the character by it. It is plain C++ with unit tests that need no graphics card.
- **The engine plays what it is told.** Which clips exist, which states a character has and when it changes state belong to the game.
- **Skinning runs on the graphics card.** Posed vertices are written each frame to a buffer the acceleration structure is refitted from, so a skinned character's shadow and reflection are its current pose.
- **Compression waits.** Clips are stored uncompressed until their count makes that a cost. The Animation Compression Library is in the pinned ports for when it does.
