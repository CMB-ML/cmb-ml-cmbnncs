"""Run selected cmbNNCS stages against one explicitly chosen multibeam variant."""
import hydra

from cmbml.sims.ex import MaskCreatorExecutor
from cmbml.sim_stats.ex import CheckPreprocessingExecutor
from cmbml.analysis.ex import (
    CommonRealPostExecutor, CommonPredPostExecutor, LossPlotExecutor,
    MakePredPowerSpectrumExecutor, BundleTrueExecutor, BundlePredExecutor,
)
from cmbnncs_local.ex import (
    ModelInitExecutor, TrainingExecutor, PredictionExecutor, PostprocessExecutor,
)
from cmbml.core import PipelineContext, LogMaker

STAGES = {
    "check": (CheckPreprocessingExecutor,),
    "init": (ModelInitExecutor,),
    "train": (TrainingExecutor,),
    "loss_plot": (LossPlotExecutor,),
    "predict": (PredictionExecutor,),
    "postprocess": (PostprocessExecutor,),
    "common_post": (MaskCreatorExecutor, CommonRealPostExecutor, CommonPredPostExecutor),
    "power_spectrum": (MakePredPowerSpectrumExecutor,),
    "bundle": (BundleTrueExecutor, BundlePredExecutor),
}


@hydra.main(version_base=None, config_path="cfg", config_name="config_cmbnncs_multibeam_v4")
def main(cfg):
    if cfg.analysis_beam not in ("NoneBeam", "Common20p6", "Planck", "CMBML"):
        raise ValueError(f"Unknown beam variant: {cfg.analysis_beam}")
    log_maker = LogMaker(cfg)
    log_maker.log_procedure_to_hydra(source_script=__file__)
    context = PipelineContext(cfg, log_maker)
    for stage in cfg.stages:
        for executor in STAGES[stage]:
            context.add_pipe(executor)
    try:
        context.prerun_pipeline()
        context.run_pipeline()
    finally:
        log_maker.copy_hydra_run_to_dataset_log()


if __name__ == "__main__":
    main()
