# DriftSense-PM

Descrição
---------
Manual de reprodutibilidade técnica do projecto DriftSense-PM. Este repositório
agrega o código, os dados processados e os artefactos necessários para reproduzir
o pipeline completo de extração de características, treino de modelos, avaliação
factorial, análise estatística e geração de gráficos.

Reproducing the paper
---------------------
*DriftSense-PdM: Experimental Evaluation of Drift Detection and Model Adaptation
Trade-offs at the Edge.* Everything below runs from the project root. Scripts
that measure time or energy must run on the Raspberry Pi 5 (pinned to core 3);
the rest are deterministic and run on any machine.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r env/requirements-paper.txt
cd scripts/driftsense_dataset
```

| Paper table / figure | Command (in `scripts/driftsense_dataset/`) | Output (under `results/driftsense_dataset/metrics/`) |
|---|---|---|
| Scenario characteristics (duration, f_eff, temperature, AccZ) | `python revision_analyses.py scenarios` | `revision/scenarios/` |
| Static detector performance (ISF / LOF / OC-SVM, 24 nominal + 595 shifted) | `python recompute_baseline_metrics.py` | `table3_recomputed/` |
| Nominal-only cross-validation AUC (model choice) | `python model_selection_nominal.py` | `revision/model_selection/` |
| OC-SVM ROC-AUC by feature subset (ablation) | `python revision_analyses.py features` | `revision/features/` |
| Static model BA / MCC per scenario | `python revision_analyses.py a0` | `revision/a0_per_scenario/` |
| Detection delays, observed false alarms (blocked and chronological) | `python revision_analyses.py stream --seeds 30 --nominal-split blocked` and `... --nominal-split chrono` | `revision/stream_return_to_nominal/{blocked,chrono}/` |
| Detector sensitivity (P, alpha, N_test, L) | `python revision_analyses.py sensitivity --seeds 10 --nominal-split blocked` | `revision/sensitivity/blocked/` |
| Scenario-averaged BA / MCC / return specificity of all strategies | `python revision_analyses.py stream --seeds 30 --nominal-split blocked --mitigation`, then `python paper_strategy_table.py` | `revision/stream_return_to_nominal/blocked_mitigation/` |
| Update latency with matched training sets (Pi 5) | `python benchmark_adaptation_size.py --reps 200 --cpu 3` | `adaptation_benchmark/` |
| 2x2 replay: activation x training data (Pi 5) | `python simulate_stream_factorial.py --reps 5 --cpu 3` | `stream_factorial/` |
| Incremental energy per operation (Pi 5 + FNIRSI FNB58) | `python power_meter_fnirsi.py -o energy_campaign_meter.csv -d 3000 -i 1` (terminal 1), `python energy_benchmark.py --rounds 5 --block 30 --idle 20 --cpu 3` (terminal 2), then `python analyze_energy.py markers --meter <meter.csv> --markers ../../results/driftsense_dataset/metrics/energy_campaign/markers.csv` | `energy_campaign/`, `energy_analysis/markers/` (raw meter log: `data/driftsense_dataset/energy/energy_campaign_meter.csv`) |
| NASA IMS strategy table and IMS figure | `python ims_validation.py` (reads `data/IMS_Bearings/raw/2nd_test/`, caches features) | `revision/ims_validation/` (figure: `ims_stream_column.pdf`) |

Not yet reproducible from a committed script: the gated-update latency
(`revision/mitigation_cost/`), the at-risk nominal exposure in the
false-alarm table (14 DET1 / 3 DET2 decisions), and the gap-window
sensitivity replay. Per-folder details are in
`results/driftsense_dataset/metrics/revision/README.md`.

**Scenario files.** The file names predate the paper's numbering:

| Paper | Raw file (`data/driftsense_dataset/raw/`) | Features (`data/driftsense_dataset/processed/`) |
|---|---|---|
| D0 nominal | `D0_dataset.csv` | `D0_dataset_features.csv` |
| D1 thermal ramp | `D1_dataset.csv` | `D1_dataset_features.csv` |
| D2 PWM step | `D2_dataset.csv` | `D2_dataset_features.csv` |
| D3 D0 + noise | `D3_dataset.csv` | `D3_dataset_features.csv` |
| D4 D2 acceleration + D1 environment | `D4_D1eD2_dataset.csv` | `D4_D1eD2_dataset_features.csv` |
| **D5** D2 + noise | **`D4_D2eD3_dataset.csv`** | **`D4_D2eD3_dataset_features.csv`** |

The D3 and D5 files hold one noise realization. The paper's results use 30
realizations (seeds 1000-1029) generated inside `revision_analyses.py`.

Third-party data
----------------
- **NASA IMS bearings** (`data/IMS_Bearings/`; test 2 is used in the paper):
  J. Lee, H. Qiu, G. Yu, J. Lin, and Rexnord Technical Services, "Bearing Data
  Set," IMS, University of Cincinnati, NASA Prognostics Data Repository, NASA
  Ames Research Center, 2007. https://data.nasa.gov/dataset/ims-bearings.
  Cite this source in any work that uses these files.
- **Case Western Reserve University bearing data** (`data/CWRU_dataset/`; not
  used in the paper): CWRU Bearing Data Center,
  https://engineering.case.edu/bearingdatacenter. Cite the Bearing Data Center
  in any work that uses these files.

These files are redistributed here for reproducibility only. The terms of the
original providers apply; the MIT licence in `LICENSE` covers this project's
code and its own recordings, not the third-party data.

Autores
-------
- Eduarda Pereira
- Gonçalo Ferreira
- Gonçalo Magalhães

Pré-requisitos
--------------
- Sistema operativo Linux (Ubuntu 20.04+ recomendado) ou Raspberry Pi OS.
- Python 3.10 ou superior.
- `git` para obter o código-fonte.
- `conda` ou `virtualenv` para isolamento do ambiente.
- `docker` apenas se pretender usar o fluxo de contentorização.

Instalação de dependências
--------------------------
O projecto disponibiliza dependências em `env/environment.yml` e em
`env/requirements.txt`.

Conda:

```bash
conda env create -f env/environment.yml
conda activate driftsense-pm
```

pip + virtualenv:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r env/requirements.txt
```

Configuração técnica
--------------------
O ficheiro central é `configs/driftsense_config.yaml`; os caminhos são relativos à raiz do projeto, por isso não é preciso editá-los. Confirme, pelo menos, os seguintes
parâmetros antes de executar a solução:

- `paths.raw_data_dir`: origem dos CSV raw.
- `paths.processed_dir`: destino dos ficheiros de features.
- `paths.models_dir`: destino dos modelos treinados.
- `paths.results_dir`: destino de métricas, relatórios e figuras.
- `system.sampling_rate_hz`: frequência de amostragem usada no processamento.
- `feature_engineering.window_size` e `feature_engineering.step_size`.

Execução da solução
-------------------
1. Ativar o ambiente criado na secção anterior.
2. Mudar para a pasta dos scripts:

```bash
cd scripts/driftsense_dataset
```

3. Executar a extracção de features:

```bash
python3 feature_engineering.py
```

4. Treinar o modelo baseline:

```bash
python3 train_baseline_full.py
```

5. Executar a avaliação factorial completa:

```bash
python3 master_script.py
```

6. Gerar análise estatística e tabelas finais:

```bash
python3 statistical_analysis.py
```

7. Gerar as figuras finais:

```bash
python3 generate_thesis_plots.py
```

Resultados esperados
--------------------
- Modelos: `models/baseline_model.pkl` e `models/scaler.pkl`.
- Métricas: `results/metrics/`.
- Figuras: `results/figures/`.
- Dados processados: `data/processed/`.

Documentação relacionada
------------------------
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) contém a reprodução técnica.
- [RUN.md](RUN.md) contém os comandos exactos de execução.
