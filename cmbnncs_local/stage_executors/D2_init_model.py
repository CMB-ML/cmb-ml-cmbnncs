import logging
import random

import numpy as np
import torch
from omegaconf import DictConfig

from cmbml.core import Asset
from cmbml.torch.pytorch_model_handler import PyTorchModel  # Import for typing hint
from cmbml.sims.random_seed_manager import SeedFactory
from .pytorch_model_base_executor import BaseCMBNNCSModelExecutor


logger = logging.getLogger(__name__)


class ModelInitExecutor(BaseCMBNNCSModelExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="model_init")
        self.out_model: Asset = self.assets_out["model"]
        out_model_handler: PyTorchModel

        self.model_num = cfg.model_num
        self.seed_factory = SeedFactory(cfg.model.model_seed)
        self.dtype = self.dtype_mapping[cfg.model.network.model_precision]

    def execute(self) -> None:
        with self.name_tracker.set_context("model_num", self.model_num):
            if self.out_model.path.exists():
                logger.info(f"Model initialization already exists: {self.out_model.path}")
                return

            seed = self.seed_factory.get_seed(model_num=self.model_num)
            logger.info(f"Initializing model {self.model_num} with seed {seed}.")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            model = self.make_model().to(device="cpu", dtype=self.dtype)
            self.out_model.write(model=model, epoch="init")
            logger.info(f"Saved model initialization: {self.out_model.path}")
