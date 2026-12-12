"""audio_track_separa - high quality vocal / accompaniment separation.

A hybrid source-separation application:

* a self-contained classical DSP engine (stereo centre extraction + REPET style
  time-median background modelling + Wiener style soft masking) that needs
  nothing but NumPy and works offline, and
* optional neural engines (Demucs v4 / HTDemucs, MDX-Net, VR arch, MDXC /
  BS-RoFormer / Mel-Band RoFormer) plugged in through thin adapters that are
  detected at runtime.

See ``docs/RESEARCH.md`` for the technology survey and the provenance of every
borrowed idea / model.
"""

__version__ = "0.1.0"
__project__ = "audio_track_separa"
