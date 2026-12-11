"""A run's random streams (PROJECT_PLAN §3.3): initial weights, data order, training masks, diffusion
timesteps and noise, and the global RNG (dropout). The initial weights are seeded from ``(run seed, stream)``
and the rest re-seeded at every epoch from ``(run seed, stream, epoch)``, so every variant at a seed draws
the same numbers and a resumed run goes on exactly.
"""

import numpy as np
import torch

from eval.masking import TrainMasker

STREAMS = ("model_init", "data_order", "train_mask", "diffusion", "global_rng")

def derive_seed(run_seed, stream, epoch=0):
    """The seed of one stream in one epoch: its own for every ``(run_seed, stream, epoch)``.

    Seeding every stream with the bare run seed would hand them all the same underlying
    sequence, so the shuffle, the masks and the noise would be copies of each other.
    """
    entropy = [run_seed, STREAMS.index(stream), epoch]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])

class RunStreams:
    """The random streams of one training run, paired across variants (PROJECT_PLAN §3.3).

    Upstream draws everything from the global RNG, where one extra draw (an extension's layer init, one more
    dropout layer) shifts every later draw and unpairs the run. Here the data order (``data_order``), the
    training masks (``train_masker``) and the diffusion timesteps and noise (``diffusion``) each have their own
    generator. Call ``seed_model_init()`` right before building the model and ``start_epoch(epoch)`` at the top
    of every epoch: every stream is then a function of ``(run_seed, epoch)`` alone, so a run resumed at an epoch
    boundary continues exactly. Dropout, from the global RNG, is the one stream this cannot pair.
    """

    def __init__(self, run_seed, strategy="random", window=None):
        """A run's three paired streams, each seeded from ``run_seed`` by name: the data order, ``TrainMasker``'s
        split (``strategy``, ``window``), and the diffusion timesteps and noise.
        """
        self.run_seed = run_seed
        self.data_order = torch.Generator().manual_seed(derive_seed(run_seed, "data_order"))
        self.train_masker = TrainMasker(derive_seed(run_seed, "train_mask"), strategy, window)
        self.diffusion = torch.Generator().manual_seed(derive_seed(run_seed, "diffusion"))

    def seed_model_init(self):
        """Seed the global RNG for building the model; build the parts every variant shares first."""
        torch.manual_seed(derive_seed(self.run_seed, "model_init"))

    def start_epoch(self, epoch):
        """Put every stream at the start of ``epoch`` (0-based)."""
        self.data_order.manual_seed(derive_seed(self.run_seed, "data_order", epoch))
        self.train_masker.generator.manual_seed(derive_seed(self.run_seed, "train_mask", epoch))
        self.diffusion.manual_seed(derive_seed(self.run_seed, "diffusion", epoch))
        torch.manual_seed(derive_seed(self.run_seed, "global_rng", epoch))
