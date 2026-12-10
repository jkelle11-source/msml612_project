"""``build_model`` (M2-1): the one place a model is built from config, in upstream CSDI's layout, with
Ext 1's and Ext 2's encoders built into it when their toggles are on."""

import yaml
import torch
from pathlib import Path
from models.csdi import CSDI_Physio
from models.missingness import MissingnessEncoder
from models.time_encoding import ContinuousTimeEncoding

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"

def config_to_dict(config):
    """Our config in upstream CSDI's nested layout (``diffusion``, ``model``), with the target strategy
    ``external``: training masks always come from ``eval.TrainMasker``, never upstream's
    ``get_randmask``.
    """
    diffusion = {**config["diffusion"], "nheads": config["model"]["n_heads"]}
    model = {key: config["model"][key] for key in ("timeemb", "featureemb", "is_unconditional")}
    model["target_strategy"] = "external"   # eval.TrainMasker's masks, never upstream's get_randmask (M2-1)
    return {"diffusion": diffusion, "model": model}

def build_model(conf, device):
    """The CSDI model ``conf`` describes, on ``device``, with the extensions it turns on.

    Builds upstream's ``CSDI_Physio``, then Ext 1's ``MissingnessEncoder`` and Ext 2's
    ``ContinuousTimeEncoding`` if ``model.use_mask_embedding`` / ``model.use_time_encoding`` are
    set, each from the init-RNG state right after the shared parts, so every variant of a seed
    shares the base's starting weights and each encoder starts the same wherever it appears
    (PROJECT_PLAN §3.3). ``model.mask_embedding_blind`` builds Ext 1-blind (M6-3).
    """

    # Ext 1-blind (M6-3). A config saved before M6-3 has no such key, and is not blind.
    blind = conf["model"].get("mask_embedding_blind", False)
    if blind and not conf["model"]["use_mask_embedding"]:
        raise ValueError("model.mask_embedding_blind blinds Extension 1's encoder: it needs model.use_mask_embedding")
    # Ext 1's encoder depth (M8-1). A config saved before M8-1 has no such key: 2, the depth it was built with.
    mask_encoder_layers = conf["model"].get("mask_encoder_layers", 2)

    model = CSDI_Physio(config_to_dict(conf),
                        device,
                        target_dim = conf["data"]["n_features"]
                        )

    state = torch.get_rng_state()

    # Extensions are built after the parts every variant shares, so those start
    # from the same weights in every variant of a run seed (README, Random streams).
    # Each is built from the init-RNG state right after them (state), so an encoder
    # starts from the same weights in every variant that has it (PROJECT_PLAN §3.3, M5-2).
    if conf["model"]["use_mask_embedding"]:
        torch.set_rng_state(state)
        model.mask_encoder = MissingnessEncoder(n_features = conf["data"]["n_features"],
                                                n_timesteps = conf["data"]["n_timesteps"],
                                                d_model = conf["diffusion"]["channels"],
                                                n_layers = mask_encoder_layers,
                                                blind = blind
                                                )

    if conf["model"]["use_time_encoding"]:
        torch.set_rng_state(state)
        model.time_encoder = ContinuousTimeEncoding(d_k = conf["model"]["time_encoding_dk"],
                                                    d_model = conf["diffusion"]["channels"])

    return model.to(device)
