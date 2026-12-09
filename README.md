# CMB-ML: cmbNNCS

This repository implements the cmbNNCS component separation method used within the CMB-ML pipeline, using the neural network implementation provided by [Guo-Jian-Wang/cmbnncs](https://github.com/Guo-Jian-Wang/cmbnncs).

It includes the code and configurations for training, inference, and analysis, as well as instructions for reproducing the cmbNNCS results. The tagged release reproduces the results from the Direct-to-Power-Spectrum ([D2PS](https://github.com/CMB-ML/e-d2ps)) paper.

## Current development workflow

For reproducing the D2PS paper (including the original pixel arrangement,
normalization and released model assets), use the tagged `v0.2.0-d2ps`
release with CMB-ML `v0.3.0-d2ps` and its README. The current development
branch uses a different planar layout and normalization and is not compatible
with those checkpoints.

Install the corresponding development version of CMB-ML (including PLANAR
preprocessing and the preprocessing checker), then install the dependencies
in `env.yaml` as described in the CMB-ML installation instructions.

From the CMB-ML repository, prepare the dataset before running this pipeline:

```bash
python main_map_common_prep.py dataset_name=YOUR_DATASET pipeline.data_preprocess.ordering=PLANAR
```

If the dataset statistics already exist, add `compute_statistics=false`.
The common preprocessing stage writes unnormalized physical maps; the
model dataset applies the configured normalization at loading time.

From this repository, use a **new** working directory for retraining:

```bash
python main_cmbnncs.py dataset_name=YOUR_DATASET working_dir=cmbNNCS_UNet8_Standard/
```

The training pipeline checks the required preprocessed maps and statistics
before executing model initialization and training. The optimization
procedure is configured under `model.train`.

## Licensing

- **Source code:** [MIT License](LICENSE).
- **Released model and supporting data assets:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE.data). A copy of the license is also available alongside the downloadable assets on Box.

## Attribution

The cmbNNCS method was proposed by [Guo-Jian Wang, Hong-Liang Shi, Ye-Peng Yan, Jun-Qing Xia, Yan-Yun Zhao, Si-Yu Li, and Jun-Feng Li (2022)](https://doi.org/10.3847/1538-4365/ac5f4a).

If you use this repository in your research, please cite the relevant publications:

- **cmbNNCS method:** [Guo-Jian Wang, Hong-Liang Shi, Ye-Peng Yan, et al. 2022, ApJS, 260, 13](https://doi.org/10.3847/1538-4365/ac5f4a).
- **CMB-ML simulation framework:** [James Amato, Yunan Xie, Leonel Medina-Varela, et al. 2025, ICCV, 9418–9430](https://doi.org/10.1109/ICCV51701.2025.00879).
