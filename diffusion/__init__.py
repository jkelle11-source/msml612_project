"""Training around the reused CSDI diffusion process.

The noise schedule, forward noising, denoising objective and reverse sampler are upstream's, vendored in
``models/csdi/main_model.py``. This package holds the training loop (``train``), the data feed (``data``),
a run's random streams (``streams``), and the runs, sweeps and studies built on them.
"""
