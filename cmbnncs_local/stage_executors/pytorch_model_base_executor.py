from typing import List, Dict, Callable
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader

from omegaconf import DictConfig

from cmbml.core import (
    BaseStageExecutor, 
    Asset,
    Split,
    )

# from ..dataset import CMBMapDataset
# from ..dummymodel import DummyNeuralNetwork
from cmbnncs_local.unet_wrapper import make_unet
from cmbnncs_local.dataset import PlanarTransform
from cmbml.core.asset_handlers import Config, NumpyMap  # Import for typing hints
from cmbml.sim_stats.utils.transforms import make_map_transforms
from cmbml.utils.patch_healpix import ring_to_planar

from cmbml.torch.pytorch_model_handler import PyTorchModel  # Must be imported to get it registered
from cmbml.utils.planck_instrument import make_instrument, Instrument


logger = logging.getLogger(__name__)


class BasePyTorchModelExecutor(BaseStageExecutor):
    dtype_mapping = {
        "float": torch.float32,
        "double": torch.float64
    }

    def __init__(self, cfg: DictConfig, stage_str) -> None:
        super().__init__(cfg, stage_str)
        self.instrument: Instrument = make_instrument(cfg=cfg)

        self.n_dets = len(self.instrument.dets)
        self.nside = cfg.scenario.nside

    def choose_device(self, force_device=None) -> None:
        if force_device:
            self.device = force_device
        else:
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

    def make_fn_template(self, split: Split, asset):
        context = dict(
            split=split.name,
            sim=self.name_tracker.sim_name_template,
            freq="{freq}"
        )
        with self.name_tracker.set_contexts(contexts_dict=context):
        # with self.name_tracker.set_context("split", split.name):
        #     # The following set_context is a bit hacky; we feed the template into itself so it is unchanged
        #     with self.name_tracker.set_context("sim", self.name_tracker.sim_name_template):

            this_path_pattern = str(asset.path)
        return this_path_pattern

    # TODO: Remove this? It's replaced in children classes
    def make_model(self):
        raise NotImplementedError("This method must be implemented in a child class.")
    #     logger.debug(f"Using {self.device} device")
    #     model = self.make_model(self.cfg)
    #     # logger.info(model)
    #     return model

    def match_data_precision(self, tensor):
        # TODO: Revisit
        # data_precision is the precision with which the data is written to file
        # model_precision is the precision with which the model is created
        # tensor is the loaded data
        # If the tensor precision doesn't match the models, convert it
        # If the tensor precision doesn't match data_precision... is there an issue?
        if self.model_precision == "float" and tensor.dtype is torch.float64:
            return tensor.float()
        if self.model_precision == "float" and tensor.dtype is torch.float32:
            return tensor
        else:
            message = f"BasePyTorchModelExecutor data conversion is partially implemented. Received from config model precision: {self.model_precision}, data precision: {self.data_precision}. Received a tensor with dtype: {tensor.dtype}."
            logger.error(message)
            raise NotImplementedError(message)


class BaseCMBNNCSModelExecutor(BasePyTorchModelExecutor):
    def __init__(self, cfg: DictConfig, stage_str) -> None:
        super().__init__(cfg, stage_str)

        if self.map_fields != "I":
            raise ValueError("cmbNNCS common preprocessing supports temperature (I) only.")
        if cfg.pipeline.data_preprocess.ordering != "PLANAR":
            raise ValueError("cmbNNCS requires PLANAR preprocessed maps.")
        self.scaling = cfg.model.preprocess.scaling

        # Statistics inputs are shared by training and prediction. Model
        # initialization does not have or require these assets.
        if stage_str in ("train", "predict"):
            self.in_scalar_stats: Asset = self.assets_in["scalar_stats"]
            self.in_cmb_stat: Asset = self.assets_in["cmb_stat"]
            self.in_obs_stat: Asset = self.assets_in["obs_stat"]
            in_scalar_stats_handler: Config
            in_cmb_stat_handler: NumpyMap
            in_obs_stat_handler: NumpyMap

        self.max_filters = cfg.model.network.max_filters
        
        nside = cfg.scenario.nside
        input_channels = cfg.scenario.detector_freqs
        kernels_size = cfg.model.network.kernels_size
        strides = cfg.model.network.strides
        mainActive = cfg.model.network.mainActive
        finalActive = cfg.model.network.finalActive
        finalBN = cfg.model.network.finalBN

        self.unet_to_make = cfg.model.network.unet_to_make

        input_c = len(input_channels)
        sides = (nside ,nside)

        self.model_dict = dict(channel_in=input_c,
                               channel_out=1,
                               kernels_size=kernels_size,
                               strides=strides,
                               extra_pads=None,
                               mainActive=mainActive,
                               finalActive=finalActive,
                               finalBN=finalBN, 
                               sides=sides)

    def build_transforms(self):
        freqs = list(self.instrument.dets.keys())
        if self.scaling in (None, "none"):
            return None, None
        if self.scaling in ("meanstdv_global", "minmax_global"):
            feature, target = make_map_transforms(
                scaling=self.scaling, freqs=freqs,
                scalar_stats=self.in_scalar_stats.read(),
            )
        elif self.scaling in ("meanstdv_local", "minmax_local"):
            def rearrange(stats):
                return ring_to_planar(stats).reshape(stats.shape[0], -1)

            local_feature_stats = {}
            for freq in freqs:
                with self.name_tracker.set_context("freq", freq):
                    local_feature_stats[str(freq)] = rearrange(
                        self.in_obs_stat.read())
            feature, target = make_map_transforms(
                scaling=self.scaling, freqs=freqs,
                local_feature_stats=local_feature_stats,
                local_target_stats=rearrange(self.in_cmb_stat.read()),
            )
        else:
            raise ValueError(f"Unknown scaling mode {self.scaling!r}.")
        return PlanarTransform(feature), PlanarTransform(target)

    def try_model(self, model):
        dummy_input = torch.rand(1, self.n_dets, 4*self.nside, 3*self.nside, device=self.device)
        result = model(dummy_input)
        logger.debug(f"Output result size: {result.size()}")

    def make_model(self):
        return make_unet(self.model_dict, self.max_filters, self.unet_to_make)
