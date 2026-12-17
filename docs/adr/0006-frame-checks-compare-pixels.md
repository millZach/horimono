# Frame checks compare pixels, and validation messages fail them

Undertow rendered frames headless in its checks but compared no pixels, so a wrong picture passed. Tatara has a capture mode that renders a fixed camera path without a desktop and writes the final frame and per-frame timings. The frame check compares that frame to a golden image kept in the repo, within a stated tolerance, and fails on any Vulkan validation message.

GitHub's hosted runners have no ray-tracing card. CI there builds both platforms and runs the unit tests. The frame check runs wherever a ray-tracing card is present, which today means the owner's build machine. A golden image changes only in a commit that says why the picture changed.
