import numpy as np
import torch
import torch.nn as nn
from .diff_models import diff_CSDI  # ADAPTED (M1-2): relative import, upstream is a flat script dir
from ..time_encoding import tslo    # ADAPTED (M5-1)


# ADAPTED (M2-1): ours. Upstream calls torch.randn_like directly, which always draws from the
# global RNG. Given a `generator` (a CPU torch.Generator) the draw comes from that instead, so
# paired runs share their noise whatever else touches the global RNG (PROJECT_PLAN §3.3). It is
# drawn on CPU and moved, since a CPU generator cannot draw on the GPU; that also makes the
# stream the same on every device. With None this is upstream's call.
def randn_like(tensor, generator=None):
    """Standard normal noise shaped like ``tensor``: from ``generator`` if given, drawn on the CPU and
    moved to the tensor's device, else from the global RNG as upstream draws it (M2-1).
    """
    if generator is None:
        return torch.randn_like(tensor)
    return torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype).to(tensor.device)


class CSDI_base(nn.Module):
    """Upstream CSDI (Tashiro et al. 2021), reused with the adaptations below.

    The CSDI model. The noise schedule, forward noising and the masked noise-prediction loss for
    training, and the reverse sampler for imputation, around the ``diff_CSDI`` denoiser. Adapted: an
    external training mask and private generators (M2-1), and the two extension hooks (M2-2, M4-2,
    M5-1).
    """
    def __init__(self, target_dim, config, device):
        """Build the side-information embeddings, the denoiser and the noise schedule from upstream's
        config layout, for ``target_dim`` features.
        """
        super().__init__()
        self.device = device
        self.target_dim = target_dim

        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = config["model"]["is_unconditional"]
        self.target_strategy = config["model"]["target_strategy"]

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if self.is_unconditional == False:
            self.emb_total_dim += 1  # for conditional mask
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )

        config_diff = config["diffusion"]
        config_diff["side_dim"] = self.emb_total_dim

        input_dim = 1 if self.is_unconditional == True else 2
        self.diffmodel = diff_CSDI(config_diff, input_dim)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)

        # ADAPTED (M4-2): ours. Extension 1's MissingnessEncoder, which models.build_model puts
        # here when model.use_mask_embedding is on, after everything above is built. None (the
        # default) computes no mask_emb, so the model is upstream's.
        self.mask_encoder = None

        # ADAPTED (M5-1): ours. Extension 2's ContinuousTimeEncoding, which models.build_model puts
        # here when model.use_time_encoding is on, after everything above is built. None (the
        # default) computes no time_enc, so the model is upstream's.
        self.time_encoder = None

    # ADAPTED (M4-2): ours. mask_emb from the conditioning mask alone, never observed_mask,
    # which still marks the held-out targets (README, input-hook contract). cond_mask is
    # (B,K,L) here; the encoder takes and returns our (B,T,D) order.
    def get_mask_emb(self, cond_mask):
        """Ext 1's embedding of the conditioning mask, ``(B, L, K, channels)``, or None without the
        encoder.
        """
        if self.mask_encoder is None:
            return None
        return self.mask_encoder(cond_mask.permute(0, 2, 1))  # (B,L,K,channels)

    # ADAPTED (M5-1): ours. time_enc from the conditioning mask alone, never observed_mask,
    # which still marks the held-out targets (README, input-hook contract). cond_mask is
    # (B,K,L) here; the encoder takes and returns our (B,T,D) order.
    def get_time_enc(self, cond_mask):
        """Ext 2's encoding of each value's TSLO, computed from the conditioning mask so held-out
        targets count as unrecorded (M5-1), or None without the encoder.
        """
        if self.time_encoder is None:
            return None
        delta = tslo(cond_mask.permute(0, 2, 1))
        return self.time_encoder(delta)  # (B,L,K,channels)

    def time_embedding(self, pos, d_model=128):
        """Sinusoidal embedding of the time points ``pos`` ``(B, L)``, ``d_model`` wide."""
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def get_randmask(self, observed_mask):
        """Upstream's random training split from the global RNGs; our runs use ``eval.TrainMasker``
        instead (M2-1).
        """
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)
        for i in range(len(observed_mask)):
            sample_ratio = np.random.rand()  # missing ratio
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1
        cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
        return cond_mask

    def get_hist_mask(self, observed_mask, for_pattern_mask=None):
        """Upstream's historical-pattern training split (and its mix with ``get_randmask``); unused
        here.
        """
        if for_pattern_mask is None:
            for_pattern_mask = observed_mask
        if self.target_strategy == "mix":
            rand_mask = self.get_randmask(observed_mask)

        cond_mask = observed_mask.clone()
        for i in range(len(cond_mask)):
            mask_choice = np.random.rand()
            if self.target_strategy == "mix" and mask_choice > 0.5:
                cond_mask[i] = rand_mask[i]
            else:  # draw another sample for histmask (i-1 corresponds to another sample)
                cond_mask[i] = cond_mask[i] * for_pattern_mask[i - 1] 
        return cond_mask

    def get_test_pattern_mask(self, observed_mask, test_pattern_mask):
        """Upstream: the observed values a test pattern leaves visible; unused here."""
        return observed_mask * test_pattern_mask


    def get_side_info(self, observed_tp, cond_mask):
        """The denoiser's side information ``(B, *, K, L)``: time and feature embeddings, plus the
        conditioning mask for a conditional model.
        """
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim).to(self.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        if self.is_unconditional == False:
            side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
            side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, generator=None,  # ADAPTED (M2-1)
        mask_emb=None, time_enc=None,  # ADAPTED (M2-2): input hooks, handed to calc_loss
    ):
        """Validation loss: the mean of ``calc_loss`` over every diffusion step."""
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t, generator=generator,  # ADAPTED (M2-1)
                mask_emb=mask_emb, time_enc=time_enc,  # ADAPTED (M2-2)
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, set_t=-1, generator=None,  # ADAPTED (M2-1)
        mask_emb=None, time_enc=None,  # ADAPTED (M2-2): input hooks, handed to the denoiser
    ):
        """Masked noise-prediction loss: noise the data at a step (random in training, ``set_t`` in
        validation), predict the noise, and average the squared error over the target values only.
        """
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B], generator=generator).to(self.device)  # ADAPTED (M2-1)
        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = randn_like(observed_data, generator)  # ADAPTED (M2-1)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise

        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)

        predicted = self.diffmodel(total_input, side_info, t, mask_emb=mask_emb, time_enc=time_enc)  # (B,K,L)  ADAPTED (M2-2)

        target_mask = observed_mask - cond_mask
        residual = (noise - predicted) * target_mask
        num_eval = target_mask.sum()
        loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        return loss

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        """The denoiser's input: conditioning values and noisy targets as two channels ``(B, 2, K, L)``
        (the noisy data alone for an unconditional model).
        """
        if self.is_unconditional == True:
            total_input = noisy_data.unsqueeze(1)  # (B,1,K,L)
        else:
            cond_obs = (cond_mask * observed_data).unsqueeze(1)
            noisy_target = ((1 - cond_mask) * noisy_data).unsqueeze(1)
            total_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)

        return total_input

    def impute(self, observed_data, cond_mask, side_info, n_samples, generator=None,  # ADAPTED (M2-1)
               mask_emb=None, time_enc=None):  # ADAPTED (M2-2): input hooks, handed to every reverse step
        """The reverse sampler, ``n_samples`` times: from noise at the targets, ``num_steps`` denoising
        steps each. Returns ``(B, n_samples, K, L)``.
        """
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)

        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.num_steps):
                    noise = randn_like(noisy_obs, generator)  # ADAPTED (M2-1)
                    noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)

            current_sample = randn_like(observed_data, generator)  # ADAPTED (M2-1)

            for t in range(self.num_steps - 1, -1, -1):
                if self.is_unconditional == True:
                    diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                    diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                else:
                    cond_obs = (cond_mask * observed_data).unsqueeze(1)
                    noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                    diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                predicted = self.diffmodel(
                    diff_input, side_info, torch.tensor([t]).to(self.device), mask_emb=mask_emb, time_enc=time_enc  # ADAPTED (M2-2)
                )

                coeff1 = 1 / self.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
                current_sample = coeff1 * (current_sample - coeff2 * predicted)

                if t > 0:
                    noise = randn_like(current_sample, generator)  # ADAPTED (M2-1)
                    sigma = (
                        (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                    ) ** 0.5
                    current_sample += sigma * noise

            imputed_samples[:, i] = current_sample.detach()
        return imputed_samples

    def forward(self, batch, is_train=1, generator=None):  # ADAPTED (M2-1): generator, see randn_like
        """Training (``is_train`` 1) or validation loss for ``batch``; with the ``external`` strategy
        the conditioning mask is ``batch['gt_mask']``, ``eval.TrainMasker``'s split (M2-1).
        """
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
        ) = self.process_data(batch)
        # ADAPTED (M2-1): target_strategy "external" is ours. The caller supplies the training
        # conditioning mask in batch["gt_mask"] (eval.TrainMasker), the way evaluation already
        # does, instead of get_randmask drawing one from the global RNGs. Upstream: `if is_train == 0:`
        if is_train == 0 or self.target_strategy == "external":
            cond_mask = gt_mask
        elif self.target_strategy != "random":
            cond_mask = self.get_hist_mask(
                observed_mask, for_pattern_mask=for_pattern_mask
            )
        else:
            cond_mask = self.get_randmask(observed_mask)

        side_info = self.get_side_info(observed_tp, cond_mask)
        mask_emb = self.get_mask_emb(cond_mask)  # ADAPTED (M4-2)
        time_enc = self.get_time_enc(cond_mask)  # ADAPTED (M5-1)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid

        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train, generator=generator,  # ADAPTED (M2-1)
                         mask_emb=mask_emb, time_enc=time_enc)  # ADAPTED (M4-2, M5-1)

    def evaluate(self, batch, n_samples, generator=None):  # ADAPTED (M2-1): generator, see randn_like
        """Impute ``batch`` ``n_samples`` times with ``gt_mask`` as the conditioning mask.

        Returns the samples ``(B, n_samples, K, L)``, the observed data, the target mask, the
        observed mask and the time points.
        """
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
        ) = self.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask

            side_info = self.get_side_info(observed_tp, cond_mask)
            mask_emb = self.get_mask_emb(cond_mask)  # ADAPTED (M4-2): once, reused at every reverse step
            time_enc = self.get_time_enc(cond_mask)  # ADAPTED (M5-1): once, reused at every reverse step

            samples = self.impute(observed_data, cond_mask, side_info, n_samples, generator=generator,  # ADAPTED (M2-1)
                                  mask_emb=mask_emb, time_enc=time_enc)  # ADAPTED (M4-2, M5-1)

            for i in range(len(cut_length)):  # to avoid double evaluation
                target_mask[i, ..., 0 : cut_length[i].item()] = 0
        return samples, observed_data, target_mask, observed_mask, observed_tp


class CSDI_PM25(CSDI_base):
    """Upstream CSDI (Tashiro et al. 2021), reused as published.

    The model for the PM2.5 air-quality data; unused here.
    """
    def __init__(self, config, device, target_dim=36):
        """``target_dim`` stations (36)."""
        super(CSDI_PM25, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        """Move a PM2.5 batch to the device in upstream's ``(B, K, L)`` layout."""
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        cut_length = batch["cut_length"].to(self.device).long()
        for_pattern_mask = batch["hist_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        for_pattern_mask = for_pattern_mask.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
        )


class CSDI_Physio(CSDI_base):
    """Upstream CSDI (Tashiro et al. 2021), reused as published.

    The model for PhysioNet 2012, which every variant builds (``models.build.build_model``).
    """
    def __init__(self, config, device, target_dim=35):
        """``target_dim`` features (35)."""
        super(CSDI_Physio, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        """Move ``batch`` to the device as floats in upstream's ``(B, K, L)`` layout.

        Returns the observed data, observed mask, time points, ``gt_mask`` (the conditioning mask),
        the pattern mask and the cut lengths (all 0).
        """
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data)).long().to(self.device)
        for_pattern_mask = observed_mask

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
        )



class CSDI_Forecasting(CSDI_base):
    """Upstream CSDI (Tashiro et al. 2021), reused as published.

    The forecasting model; unused here.
    """
    def __init__(self, config, device, target_dim):
        """``target_dim`` features, of which training samples ``num_sample_features``."""
        super(CSDI_Forecasting, self).__init__(target_dim, config, device)
        self.target_dim_base = target_dim
        self.num_sample_features = config["model"]["num_sample_features"]

    def process_data(self, batch):
        """Move a forecasting batch to the device in upstream's layout, with each feature's id."""
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()

        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data)).long().to(self.device)
        for_pattern_mask = observed_mask

        feature_id=torch.arange(self.target_dim_base).unsqueeze(0).expand(observed_data.shape[0],-1).to(self.device)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
            feature_id, 
        )        

    def sample_features(self,observed_data, observed_mask,feature_id,gt_mask):
        """Keep a random ``num_sample_features`` of the features of each training sample."""
        size = self.num_sample_features
        self.target_dim = size
        extracted_data = []
        extracted_mask = []
        extracted_feature_id = []
        extracted_gt_mask = []
        
        for k in range(len(observed_data)):
            ind = np.arange(self.target_dim_base)
            np.random.shuffle(ind)
            extracted_data.append(observed_data[k,ind[:size]])
            extracted_mask.append(observed_mask[k,ind[:size]])
            extracted_feature_id.append(feature_id[k,ind[:size]])
            extracted_gt_mask.append(gt_mask[k,ind[:size]])
        extracted_data = torch.stack(extracted_data,0)
        extracted_mask = torch.stack(extracted_mask,0)
        extracted_feature_id = torch.stack(extracted_feature_id,0)
        extracted_gt_mask = torch.stack(extracted_gt_mask,0)
        return extracted_data, extracted_mask,extracted_feature_id, extracted_gt_mask


    def get_side_info(self, observed_tp, cond_mask,feature_id=None):
        """``CSDI_base.get_side_info`` with feature embeddings by feature id."""
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, self.target_dim, -1)

        if self.target_dim == self.target_dim_base:
            feature_embed = self.embed_layer(
                torch.arange(self.target_dim).to(self.device)
            )  # (K,emb)
            feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        else:
            feature_embed = self.embed_layer(feature_id).unsqueeze(1).expand(-1,L,-1,-1)
        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        if self.is_unconditional == False:
            side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
            side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def forward(self, batch, is_train=1):
        """Training or validation loss for a forecasting batch."""
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            _,
            feature_id, 
        ) = self.process_data(batch)
        if is_train == 1 and (self.target_dim_base > self.num_sample_features):
            observed_data, observed_mask,feature_id,gt_mask = \
                    self.sample_features(observed_data, observed_mask,feature_id,gt_mask)
        else:
            self.target_dim = self.target_dim_base
            feature_id = None

        if is_train == 0:
            cond_mask = gt_mask
        else: #test pattern
            cond_mask = self.get_test_pattern_mask(
                observed_mask, gt_mask
            )

        side_info = self.get_side_info(observed_tp, cond_mask, feature_id)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid

        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train)



    def evaluate(self, batch, n_samples):
        """Forecast ``batch`` ``n_samples`` times."""
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            _,
            feature_id, 
        ) = self.process_data(batch)

        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask * (1-gt_mask)

            side_info = self.get_side_info(observed_tp, cond_mask)

            samples = self.impute(observed_data, cond_mask, side_info, n_samples)

        return samples, observed_data, target_mask, observed_mask, observed_tp
