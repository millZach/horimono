# Indirect light is one traced bounce

Milestone 1 lit everything the sun did not reach with one sky colour, scaled by a ray that asked only whether the sky was blocked. Its review found two stand-ins in that: a blocked ray still let some light through, and surfaces seen in reflections were lit by a constant. The training yard's look depends on light that has bounced. The ceiling under the eaves is lit by the court, the white plaster takes warmth from the earth, and the covered walk is bright though no sun reaches inside it.

- **A diffuse ray replaces the occlusion ray.** Each pixel sends a ray into the hemisphere over its surface. A ray that leaves the scene returns the sky's own light from that direction. A ray that hits a surface returns that surface as lit by the sun, with a shadow ray, and by what it gives off itself.
- **One bounce.** The surface a ray hits is not lit by further rays. Light after the first bounce comes from the engine's own previous result where it has one. Nothing is added to stand for the rest.
- **No constant ambient anywhere.** A point no light can reach is black. That holds on a surface seen directly and on one seen in a reflection.
- **It is filtered like the other ray effects:** traced at reduced resolution where that is needed, gathered over time and smoothed in space against depth and normal, within the frame budget of the milestone.
- **Things that give off light are lights.** The cooker turns each emissive surface of the art into a small light with its place, colour and strength, so a lantern lights what is round it without noise. The surface itself still shows in rays.
- **The game owns the sky and the hour.** The engine asks the game's sky model for light in a direction, as it does today. Which surfaces are lit at which hour is the game's choice, through the per-frame hook.
