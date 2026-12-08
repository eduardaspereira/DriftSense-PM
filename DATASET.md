# DriftSense-PM: Dataset
---
## 1. Visão Geral

Este dataset foi recolhido para avaliar a deteção de alterações e a adaptação de modelos na *Edge* sob mudanças do regime de operação. O sensor Nicla Sense ME mede aceleração triaxial, temperatura e humidade; o Arduino Portenta C33 faz a aquisição e envia as amostras por USB série (115200 baud) para um Raspberry Pi 5. O equipamento monitorizado é uma pequena ventoinha de 3 V com hélice direcional.

Os cenários representam **alterações controladas da distribuição das entradas e do regime de operação** (*data drift*), não *concept drift* verificado. **Nenhum cenário contém uma falha mecânica real.**

### Resumo Técnico
| Parâmetro | Valor |
|-----------|-------|
| **Gravações físicas** | 3 (D0, D1, D2), no mesmo dia, pela ordem D0 → D2 → D1, sem período de estabilização imposto |
| **Duração** | D0 653 s, D1 632 s, D2 888 s (inclui 249 s de interrupções); ~32 min no total |
| **Cenários** | 6 (D0–D5): 3 físicos, 1 combinação lógica (D4), 2 sintéticos com ruído (D3, D5) |
| **Amostras por cenário** | ~1204 |
| **Janelas por cenário** | 119 (20 amostras, passo de 10, sobreposição de 50%) |
| **Taxa de amostragem** | 2 Hz nominal; 1.84–1.91 Hz efetiva dentro de sessões contínuas |
| **Resolução temporal** | 1 s (timestamps `HH:MM:SS`) |
| **Canais** | AccX, AccY, AccZ (LSB; ~4096 LSB/g), temperatura (°C), humidade (%) |
| **Features por janela** | 26 (21 temporais, 3 espectrais, 2 ambientais) |
| **Tamanho** | raw ~376 KB, processado ~128 KB |
| **Formato** | CSV |

**Limitação importante:** a 2 Hz o limite de Nyquist é ≤ 1 Hz, abaixo das frequências do rotor, da passagem das pás e dos rolamentos. As features captam variações lentas (projeção da gravidade, *offset* do sensor, movimento de baixa frequência, temperatura e humidade), não harmónicos de vibração mecânica. As médias dos eixos derivam até 15 LSB (~3.7 mg) dentro do próprio D0.

## 2. Cenários

| Artigo | Construção | Tipo | Detalhes medidos |
|---|---|---|---|
| **D0** | Funcionamento nominal, 50% PWM | Física | 653 s; 1.84 Hz; 19.7 → 19.1 °C |
| **D1** | Rampa térmica com secador de cabelo dirigido ao equipamento | Física | 632 s; 1.91 Hz; 21.2 → 36.6 °C |
| **D2** | Degrau do PWM comandado de 50% para 75% | Física | 888 s; 1.88 Hz dentro das sessões (1.36 Hz com interrupções); 4 sessões separadas por interrupções de 9, 172 e 68 s; o instante do degrau não ficou registado |
| **D3** | D0 + ruído Gaussiano de média zero em cada eixo de aceleração, σ = 0.15·sd(eixo); sem *bias* | Sintética | Mesma linha temporal de D0 |
| **D4** | Aceleração de D2 + temperatura e humidade de D1 | Combinação lógica (não é uma gravação física) | Tempos de D2, ambiente de D1 |
| **D5** | D2 + ruído Gaussiano, σ = 0.15·sd(eixo); sem *bias* | Sintética | Mesma linha temporal de D2 |

Notas:
- D1 começou 2 °C acima da temperatura no fim de D2.
- Seis janelas de D2, D4 e D5 (3, 4, 30, 31, 63 e 64) atravessam interrupções de aquisição.
- Os ficheiros D3 e D5 contêm uma única realização do ruído. Os resultados do artigo usam 30 realizações (sementes 1000–1029), geradas em `scripts/driftsense_dataset/revision_analyses.py`.
- `raw/gerar_ruidoD3.py` é um script antigo: adiciona um *bias* de +20 LSB que **não** está presente no `D3_dataset.csv` versionado (a média difere de D0 em ~0.01 LSB). Não o use para regenerar D3.

## 3. Ficheiros e nomenclatura do artigo

Os nomes dos ficheiros são anteriores à numeração do artigo. **O cenário D5 do artigo é o ficheiro `D4_D2eD3_dataset.csv`**; o D4 do artigo é `D4_D1eD2_dataset.csv`.

| Artigo | `raw/` | `processed/` |
|---|---|---|
| D0 | `D0_dataset.csv` | `D0_dataset_features.csv` |
| D1 | `D1_dataset.csv` | `D1_dataset_features.csv` |
| D2 | `D2_dataset.csv` | `D2_dataset_features.csv` |
| D3 | `D3_dataset.csv` | `D3_dataset_features.csv` |
| D4 | `D4_D1eD2_dataset.csv` | `D4_D1eD2_dataset_features.csv` |
| **D5** | **`D4_D2eD3_dataset.csv`** | **`D4_D2eD3_dataset_features.csv`** |

**Ficheiros raw** (sem linha de cabeçalho), colunas por ordem:
`Timestamp, Scenario, Temp, Hum, AccX, AccY, AccZ, SysState, SampleCount`.

**Ficheiros processados:** uma linha por janela, coluna `Scenario` + 26 features:
- por eixo (X, Y, Z): `Mean`, `Std`, `Max`, `Min`, `RMS`, `Skew`, `Kurt` e `PeakFreq_Hz`;
- `Temp_Mean` e `Hum_Mean`.

`PeakFreq_Hz` é o índice do maior componente não nulo da FFT real da janela, expresso na grelha nominal de 0.1 Hz. Deve ser lido como um rótulo de *bin* da DFT, não como uma estimativa de frequência física.

**Energia** (`energy/`):
- `energy_campaign_meter.csv`: registo do FNIRSI FNB58 (placa Raspberry Pi 5 completa, ~98 Hz, 24.3 min) usado no artigo.
- `energia_final_A*.csv`: registos antigos de *replays*, substituídos pela campanha acima.

Os valores medidos de cada cenário estão em `results/driftsense_dataset/metrics/revision/scenarios/scenarios.csv`, e os comandos para reproduzir o artigo estão no README.md ("Reproducing the paper").

## 4. Dados de terceiros

- **NASA IMS Bearings** (`data/IMS_Bearings/`): J. Lee, H. Qiu, G. Yu, J. Lin e Rexnord Technical Services, "Bearing Data Set", IMS, University of Cincinnati, NASA Prognostics Data Repository, NASA Ames Research Center, 2007. https://data.nasa.gov/dataset/ims-bearings
- **CWRU Bearing Data Center** (`data/CWRU_dataset/`): Case Western Reserve University, https://engineering.case.edu/bearingdatacenter

Estes ficheiros são redistribuídos apenas para reprodutibilidade; aplicam-se os termos dos fornecedores originais e devem ser citados em qualquer publicação. A licença MIT do repositório não cobre estes dados.
