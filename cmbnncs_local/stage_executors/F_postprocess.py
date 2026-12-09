from typing import NamedTuple
from pathlib import Path
import logging

import numpy as np

from multiprocessing import Pool

from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.utils.patch_healpix import planar_to_ring

from cmbml.core import (
    BaseStageExecutor,
    GenericHandler,
    Asset
    )
from cmbml.core.asset_handlers import (
    NumpyMap,
    HealpyMap
    )


logger = logging.getLogger(__name__)


class FrozenAsset(NamedTuple):
    path: Path
    handler: GenericHandler


class TaskTarget(NamedTuple):
    asset_in: FrozenAsset
    asset_out: FrozenAsset
    all_map_fields: str
    map_units: str


class PostprocessExecutor(BaseStageExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        # TODO: remove self.stage_str; pass it as a parameter to the super.init()
        # The following string must match the pipeline yaml
        super().__init__(cfg, stage_str="postprocess")

        self.out_cmb_asset: Asset = self.assets_out["cmb_map"]
        out_cmb_map_handler: HealpyMap

        self.in_cmb_asset: Asset = self.assets_in["cmb_map"]
        in_cmb_map_handler: NumpyMap

        self.map_units = self.cfg.scenario.units
        self.num_processes = self.cfg.model.postprocess.num_processes

    def execute(self) -> None:
        logger.debug(f"Running {self.__class__.__name__} execute().")

        # Tasks are items on a to-do list
        #   For each simulation, we compare the prediction and target
        #   A task contains labels, file names, and handlers for each sim
        tasks = self.build_tasks()

        # Run the first task outside multiprocessing for easier debugging.
        if not tasks:
            return
        first_task = tasks.pop(0)
        self.try_a_task(parallel_postprocess, first_task)

        self.run_all_tasks(parallel_postprocess, tasks)

    def build_tasks(self):
        tasks = []
        for epoch in self.model_epochs:
            for split in self.splits:
                for sim in split.iter_sims():
                    context = dict(split=split.name, sim_num=sim, epoch=epoch)
                    with self.name_tracker.set_contexts(contexts_dict=context):
                        cmb_asset_in = self.make_frozen_asset(self.in_cmb_asset)
                        cmb_asset_out = self.make_frozen_asset(self.out_cmb_asset)
                        x = TaskTarget(
                            asset_in=cmb_asset_in,
                            asset_out=cmb_asset_out,
                            all_map_fields=self.cfg.scenario.map_fields,
                            map_units=self.map_units,
                        )
                    tasks.append(x)
        return tasks

    @staticmethod
    def make_frozen_asset(asset: Asset):
        return FrozenAsset(path=asset.path, handler=asset.handler)

    def try_a_task(self, _process, task: TaskTarget):
        """
        Clean one map outside multiprocessing,
        to avoid painful debugging within multiprocessing.
        """
        _process(task)
        logger.info(f"First simulation postprocessed by {self.__class__.__name__} without errors.")

    def run_all_tasks(self, process, tasks):
        if not tasks:
            return
        logger.info(f"Running postprocess on {len(tasks)} tasks across {self.num_processes} workers.")
        if self.num_processes == 1:
            for task in tqdm(tasks):
                process(task)
            return
        with Pool(processes=self.num_processes) as pool:
            # Create an iterator from imap_unordered and wrap it with tqdm for progress tracking
            task_iterator = tqdm(pool.imap_unordered(process, tasks), total=len(tasks))
            # Iterate through the task_iterator to execute the tasks
            for _ in task_iterator:
                pass


def parallel_postprocess(task_target: TaskTarget):
    tt = task_target
    in_asset = tt.asset_in
    in_map = in_asset.handler.read(in_asset.path)

    prepped_map = postprocess_map(
        all_map_fields=tt.all_map_fields,
        map_data=in_map,
    )

    out_asset = tt.asset_out
    out_asset.handler.write(path=out_asset.path, 
                            data=prepped_map,
                            nest=False,
                            column_names=[f"STOKES_{f}" for f in tt.all_map_fields],
                            column_units=[tt.map_units] * len(tt.all_map_fields))


def postprocess_map(all_map_fields: str, map_data: np.ndarray) -> np.ndarray:
    """Restore RING ordering; prediction has already inverted normalization."""
    if map_data.ndim != 3 or map_data.shape[0] != len(all_map_fields):
        raise ValueError(f"Unexpected prediction shape {map_data.shape} for {all_map_fields}.")
    return planar_to_ring(map_data)
