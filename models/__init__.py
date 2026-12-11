"""The model: the vendored CSDI denoiser (``models.csdi``), Ext 1's ``MissingnessEncoder``, Ext 2's
``ContinuousTimeEncoding``, and ``build.build_model``, the one place a model is built from the config.

The extensions' outputs, ``mask_emb`` and ``time_enc``, are added to the denoiser's input, never to the
attention logits; with both None the model is base CSDI.
"""
