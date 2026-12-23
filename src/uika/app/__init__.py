"""Uika desktop app: pick a song and its lyrics, get an Aegisub ``.ass`` file.

The logic lives in plain modules that need neither a display nor the network to be tested; only
:mod:`uika.app.gui` imports tkinter. Run it with ``python -m uika.app`` (window) or
``python -m uika.app --song S --lyrics L --out O`` (no window).

* :mod:`~uika.app.store`      the per-user app folder and the (tiny) settings file
* :mod:`~uika.app.manifest`   ``models.json``: what to download, from where, with which checksum
* :mod:`~uika.app.download`   resumable, checksummed, cancellable download
* :mod:`~uika.app.ffmpeg`     find / install ffmpeg
* :mod:`~uika.app.refiner`    which Stage B model to use
* :mod:`~uika.app.provision`  first-run setup (check what is missing, download it)
* :mod:`~uika.app.lyrics`     clean pasted lyrics and turn kanji into romaji
* :mod:`~uika.app.worker`     the pipeline on a background thread, talking through a queue
* :mod:`~uika.app.dropping`   what dropped files do (pure decisions; the window carries them out)
"""
