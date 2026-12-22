"""Kugiri desktop app: pick a song and its lyrics, get an Aegisub ``.ass`` file.

The logic lives in plain modules that need neither a display nor the network to be tested; only
:mod:`kugiri.app.gui` imports tkinter. Run it with ``python -m kugiri.app`` (window) or
``python -m kugiri.app --song S --lyrics L --out O`` (no window).

* :mod:`~kugiri.app.store`      the per-user app folder and the (tiny) settings file
* :mod:`~kugiri.app.manifest`   ``models.json``: what to download, from where, with which checksum
* :mod:`~kugiri.app.download`   resumable, checksummed, cancellable download
* :mod:`~kugiri.app.ffmpeg`     find / install ffmpeg
* :mod:`~kugiri.app.refiner`    which Stage B model to use
* :mod:`~kugiri.app.provision`  first-run setup (check what is missing, download it)
* :mod:`~kugiri.app.lyrics`     clean pasted lyrics and turn kanji into romaji
* :mod:`~kugiri.app.worker`     the pipeline on a background thread, talking through a queue
* :mod:`~kugiri.app.dropping`   what dropped files do (pure decisions; the window carries them out)
"""
