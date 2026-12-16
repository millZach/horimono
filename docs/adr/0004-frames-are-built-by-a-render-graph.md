# Frames are built by a render graph

Undertow's renderer called its passes in a hand-written order and tracked image states by hand, which made every new pass a risk to the ones around it. In Tatara each pass declares the resources it reads and writes. The render graph orders the passes, creates and frees transient resources, and inserts the image layout transitions. No pass is ordered by hand, and a pass that nothing reads is dropped.

This is decided before the first frame because retrofitting it later means rewriting the renderer.
