# Vulkan 1.3 with hardware ray tracing required

Horimono is an open world with a changing time of day, so lighting cannot be baked, and Zach chose to require a ray-tracing graphics card so there is one lighting path to build and keep correct. Tatara targets Vulkan 1.3 and requires `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`. On a card without them it exits with a message that names what is missing.

The renderer is hybrid: surfaces are rasterised, and shadows, ambient light and reflections are traced with ray queries from ordinary shaders. Ray queries were chosen over the separate ray-tracing pipeline because they slot into a rasterised frame without a second shader model. The ray-tracing pipeline stays available for a reference path tracer later.

The performance target is 60 frames a second at 1920 x 1080 on an RTX 4060 (8 GB).

## Considered options

- **Ray tracing optional, with a rasterised fallback.** Rejected by Zach: two lighting paths to build and keep looking alike.
- **Baked lighting, as in Undertow.** Rejected: the world streams and the sun moves.
