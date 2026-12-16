# One pinned build command for both desktops

Undertow built on Windows through CMake and a PowerShell script, and on Linux through a separate Python script that called the compiler directly, so the two platforms drifted. Tatara has one entry point, `python tools/build.py`, that works the same on Windows and Linux: it fetches dependencies at pinned versions (vcpkg in manifest mode, with the vcpkg commit and the baseline both pinned), configures through CMake presets, compiles shaders, builds, and runs the checks. Language level is C++20. A failed shader, test or frame check fails the command.

We keep Undertow's good idea, a pinned and hash-checked build that is the same on every machine, and drop its two-script split.
