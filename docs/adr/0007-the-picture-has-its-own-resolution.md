# The picture is rendered at its own resolution, chosen to hold the frame time

The first build drew every pass at the window's size. It met its frame-time target at 1920 x 1080 and missed it on larger screens: full screen on a 2560 x 1600 laptop panel ran at about 43 frames a second at night. Ray-traced passes cost by the pixel, and the game has to hold 60 frames a second on whatever screen it is given.

Tatara renders the scene at a render resolution that is separate from the window's, then scales the finished picture to the window. Text and the overlay are drawn at the window's resolution, so they stay sharp. By default the engine chooses the render resolution itself: never more pixels than 1920 x 1080 holds, and fewer when the measured frame time runs over its budget, down to a floor below which it stops. A fixed scale can be set for checks and comparisons, and capture mode uses the full requested size unless told otherwise, so golden images stay exact.

This is not a temporal or vendor upscaler. Those can replace the final scaling step later without changing this decision.
