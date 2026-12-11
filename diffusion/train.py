"""The training loop around the reused CSDI diffusion process: ``TrainMasker``'s conditioning masks in place
of upstream's own, the two training regimes (``REGIMES``), and the CUDA settings every run shares
(deterministic kernels, ``protocol.tf32``).
"""

import os

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.nn.utils import clip_grad_norm_
from diffusion.streams import RunStreams
from diffusion.data import train_loader, to_batch
from models.build import build_model

# The training regimes (train.regime): TrainMasker's strategy and the holdout validation tracks;
# test scoring is the same in both.
REGIMES = {"random": {"strategy": "random", "holdout": "random"},
           "block-aware": {"strategy": "mix", "holdout": "block"}}

def regime_name(config):
    """``random`` or ``block-aware``, from ``train.regime`` (older configs have none: random)."""
    regime = config["train"].get("regime", "random")
    if regime not in REGIMES:
        raise ValueError(f"train.regime must be one of {list(REGIMES)}, not {regime!r}")
    return regime

def use_deterministic_kernels():
    """Make reruns bit-identical on CUDA too.

    Some CUDA kernels add floating-point numbers in whatever order their threads finish, so identical runs
    drift apart. cuBLAS reads CUBLAS_WORKSPACE_CONFIG when CUDA first runs a matrix multiply, so call this
    before any CUDA work. The switch is process-wide and stays on.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

def use_tf32(on):
    """Let CUDA compute float32 matrix multiplies and cuDNN convolutions in TF32, or not.

    ``protocol.tf32`` decides it, the same for every run. Off overrides PyTorch's default of TF32 convolutions
    on an A100, L4 or H100; a T4, MPS and the CPU have no TF32. Process-wide, like the kernels switch.
    """
    precision = "tf32" if on else "ieee"
    torch.backends.cuda.matmul.fp32_precision = precision
    torch.backends.cudnn.conv.fp32_precision = precision

def train(config, dataset, run_seed, device, on_epoch_end = None, on_step_end = None, on_batch = None,
          on_start = None, on_checkpoint = None, resume = None):
    """Train one model; returns ``(model, history)``, the history of the epochs trained in this call.

    ``on_checkpoint(state)`` is called after ``on_epoch_end`` at the end of every epoch, with the epoch and the
    model, optimizer and scheduler states: all a run needs to resume. ``resume`` is such a state: the model is
    still built from the run seed and handed to ``on_start`` as built, then given the state. Every stream is a
    function of the run seed and the epoch, so a resumed run ends exactly as an unbroken one.
    """

    use_deterministic_kernels()
    use_tf32(config["protocol"].get("tf32", False))     # older configs have none: float32

    streams = RunStreams(run_seed, REGIMES[regime_name(config)]["strategy"],
                         config["protocol"]["block_window_hours"])
    streams.seed_model_init()

    model = build_model(config, device)

    # The starting weights as built, for the pairing hashes: a copy, so the hook cannot change them.
    if on_start is not None:
        on_start({key: value.detach().clone() for key, value in model.state_dict().items()})

    train_config = config["train"]
    
    optimizer = Adam(model.parameters(), 
                     lr = train_config["lr"],
                     weight_decay = train_config["weight_decay"])
    
    # Never drop before epoch 1: upstream's int(0.75 * epochs) is 0 for a 1-epoch run, which drops the
    # learning rate before the first step. From 2 epochs on the milestones are upstream's.
    scheduler = MultiStepLR(optimizer = optimizer, 
                            milestones = [
                                max(1, int(f * train_config["epochs"]))
                                for f in train_config["lr_milestones"]
                                ],gamma = train_config["lr_gamma"])
    
    loader = train_loader(dataset = dataset,
                          batch_size = train_config["batch_size"],
                          generator = streams.data_order)
    
    max_norm = float("inf") if train_config["clip_grad_norm"] is None else train_config["clip_grad_norm"]

    first_epoch = 0
    if resume is not None:              # after on_start, so the pairing hash is of the weights as built
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        first_epoch = resume["epoch"] + 1

    train_history = []

    for epoch in range(first_epoch, train_config["epochs"]):
        
        streams.start_epoch(epoch)
        
        model.train()
        
        for values, mask in loader:
        
            cond_mask, _ = streams.train_masker(mask)

            if on_batch is not None:
                drawn = (values.clone(), mask.clone(), cond_mask.clone())

            optimizer.zero_grad()

            loss = model(to_batch(values, mask, cond_mask),
                         generator = streams.diffusion)

            # For the pairing hashes: copies of this step's batch and masks, and the diffusion generator's state;
            # called after the forward pass, so the hook cannot reach training.
            if on_batch is not None:
                on_batch(epoch, *drawn, streams.diffusion.get_state())

            loss.backward()
            
            grad_norm = clip_grad_norm_(model.parameters(), max_norm)
            
            optimizer.step()
            
            train_history.append({"epoch": epoch,
                                  "loss": loss.item(),
                                  "grad_norm": grad_norm.item(),
                                  "lr": scheduler.get_last_lr()[0]})

            # the run log and wandb read each step's record here
            if on_step_end is not None:
                on_step_end(dict(train_history[-1]))

        scheduler.step()
        
        if on_epoch_end is not None:
            on_epoch_end(epoch, model)

        if on_checkpoint is not None:
            on_checkpoint({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict()})

    return model, train_history
        
        
            
            
        
        
    
    