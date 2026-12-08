# Revisão do artigo DriftSense-PdM: como foi resolvido cada comentário

Atualizado a 2026-11-30. Este ficheiro serve para rever, comentário a comentário de
`comentarios.md`, **o que foi feito, com que resultado e onde está no artigo**.

- **O texto já está no artigo:** todas as alterações foram aplicadas diretamente em `paper/main.tex`.
  A versão submetida está guardada em `paper/main_submetido_backup.tex` (para comparar:
  `diff paper/main_submetido_backup.tex paper/main.tex`).
- **Marcas `% TODO` no `main.tex`:** assinalam o que só os autores podem fazer (lista na secção 4).
- **Todos os números** vêm de ficheiros em `results/driftsense_dataset/metrics/` e podem ser
  reproduzidos com os comandos da secção 6. Nenhum cenário foi gravado de novo; apenas foi feita uma
  nova campanha de energia com o FNB58.
- **Compilação verificada:** o `main.tex` compila sem erros nem linhas a transbordar. Tem 10 páginas
  antes da bibliografia (a versão submetida tinha 9 com bibliografia). Ver a secção 5 para
  sugestões de onde cortar, caso o limite de páginas da conferência o exija.

**Legenda do estado**

| Marca | Significado |
|---|---|
| ✅ | Resolvido: análise feita, verificada e texto aplicado no `main.tex` |
| ✏️ | Só exigia alteração de texto, já aplicada |
| 🔁 | O PDF submetido já respondia; ficaram apenas pequenos acertos |
| ⚠️ | Falta algo que só os autores podem fazer (ler artigos citados, desenhar a figura, decidir, laboratório) |

---

## 1. Primeiro: problemas encontrados nos dados e no código

Ao verificar os comentários encontrei 15 problemas que tornavam falsas afirmações do PDF submetido.
**Decisão tomada (2026-11-27): adotar os valores recalculados.** Todos os valores antigos abaixo
foram retirados do artigo e substituídos.

| # | Problema | Consequência no `main.tex` |
|---|---|---|
| F1 | **D4 não é uma sobreposição física de D1 e D2:** o ficheiro tem as acelerações de D2 (100 %) e a temperatura/humidade de D1. É uma junção lógica. | Tabela II e texto de III-D descrevem D4 como combinação lógica. |
| F2 | **O ficheiro `D4_D2eD3` é o D5 do artigo** (D2 + ruído gaussiano, sem bias). O D5 existia e estava no conjunto de teste. | D5 incluído em todas as análises. |
| F3 | **D3 não tem o bias de 20 mg** (só ruído). As unidades são LSB, não mg (≈ 0,24 mg/LSB). | "β_offset = 20 mg" e "seed 42" retirados; unidades em LSB. |
| F4 | **A frequência efetiva não é 2,0 Hz:** 1,84 Hz (D0), 1,91 Hz (D1), 1,36 Hz (D2/D4/D5, com falhas de aquisição de 9, 68 e 172 s). | III-B reporta as taxas reais. |
| F5 | **Cada cenário tem 119 janelas, não 1200** (1200 é o número de amostras). | Retirados os "1200 windows" e a estimativa de 6005 s. |
| F6 | **A Fig. 5 não é reproduzível** (mostra 1000 + 1000 janelas para D4). | Fig. 5 retirada; contagens reais em texto (IV-D). |
| F7 | **Os F1 85,76 / 58,10 / 32,78 % e a Tabela V antiga não têm script que os gere** (só aparecem no relatório PEI). | Substituídos por valores recalculados. |
| F8 | **O próprio D0 deriva:** em 11 min, AccZ 1081 → 1066 LSB, AccY 1445 → 1455 LSB, temperatura 19,66 → 19,14 °C. | Explica a especificidade 0,417; motivou o desenho "blocked" (III-E). |
| F9 | **A matemática de III-B (janela de Hann, PSD, potência espectral integrada) não corresponde ao código**, que usa a FFT sem janela e não tem potência espectral. | III-B reescrita para corresponder ao código; equações (1)–(2) retiradas. |
| F10 | **O DET2 implementado ≠ descrito:** referência = todas as janelas de treino (não 200), N_test = 20 (não 50), feature fixa AccX_RMS (não "maior variância"); config α = 0,01 (artigo 0,001). | III-C corrigida; config passou a α = 0,001. |
| F11 | **O algoritmo implementado ≠ Algoritmo 1** (o `master_script.py` adaptava A2 uma só vez e sem lockout) e o `master_script.py` nem corria. | Algoritmo 1 substituído pelo que é executado; script corrigido. |
| F12 | **A escolha do modelo usou o conjunto de teste** (`train_baseline_full.py`). | Declarado em IV-A, com verificação só com dados nominais. |
| F13 | **As latências 261 / 13,6 ms são totais por stream, não por atualização**; o 19,3× não é um speedup por atualização. | Retirado; nova Tabela VII. |
| F14 | **Os registos de energia antigos têm durações diferentes** (47,6 / 96,9 / 43,5 s): 223 J vs 503 J não são comparáveis. | Redução de 55,5 % e Fig. 4 retiradas; energia medida de novo. |
| F15 | O artigo dizia scikit-learn 1.2.2; o Pi usa 1.8.0. | Versão corrigida (III-A). |

---

## 2. Tabela-resumo

(`comentarios.md` repete dois comentários, "Comparabilidade A1/A2" e "Reprodutibilidade das
perturbações"; cada um aparece aqui uma vez.)

| # | Pri. | Comentário | Estado | Onde no `main.tex` | Falta |
|---|---|---|---|---|---|
| 3.1 | P1 | Alinhamento do título | 🔁 | título | nada |
| 3.2 | P1 | Contribuição principal no resumo | ✅ | Abstract | nada |
| 3.3 | P0 | Concept drift vs data drift | 🔁 ✏️ | I, II, III-C | nada |
| 3.4 | P1 | Questão de investigação | 🔁 ✏️ | I | nada |
| 3.5 | P1 | Contribuições como conhecimento novo | ✅ | I (último parágrafo antes do roteiro) | nada |
| 3.6 | P1 | Originalidade | 🔁 | II | nada |
| 3.7 | P2 | Fundamentação do research gap | ⚠️ | I (`% TODO`) | acrescentar referências |
| 3.8 | P2 | Rigor da Tabela I | ✏️ ⚠️ | Tabela I | verificar cada célula nos artigos |
| 3.9 | P2 | Ambiente experimental | ✅ | III-A | nada |
| 3.10 | P3 | Figura da arquitetura | ⚠️ | Fig. 1 (`% TODO`) | redesenhar |
| 3.11 | P0 | Amostragem a 2 Hz e validade das features | ✅ | III-B, IV-G | opcional: aquisição a alta frequência |
| 3.12 | P2 | Justificação das features espectrais | ✅ | III-B, IV-A, Tabela IV | nada |
| 3.13 | P2 | Parâmetros dos detetores | ✅ | III-C, IV-B, Tabela VI | nada |
| 3.14 | P1 | **Comparabilidade A1 vs A2** | ✅ | III-C, IV-C, Tabela VII | nada |
| 3.15 | P0 | Afirmação prematura sobre catastrophic forgetting | ✅ | III-C, IV-E | nada |
| 3.16 | P2 | Coerência do algoritmo | ✅ | Algoritmo 1, III-C | nada |
| 3.17 | P2 | Reprodutibilidade das perturbações | ✅ | Tabela II, III-D | nada |
| 3.18 | P1 | Independência dos ensaios | ✅ (parcial) | III-D, IV-B | opcional: repetir sessões físicas |
| 3.19 | P1 | Validação cronológica e data leakage | ✅ | III-E, IV-A | nada |
| 3.20 | P0 | Métricas da Tabela III | ✅ | IV-A, Tabela III | nada |
| 3.21 | P1 | Robustez da deteção e falsos alarmes | ✅ | IV-B, Tabela V | opcional: gravação nominal longa |
| 3.22 | P1 | Validade estatística das repetições | ✅ | IV-B, Tabela V | nada |
| 3.23 | P2 | Disponibilização dos registos | ✅ ⚠️ | III-A (`% TODO`) | decidir repositório/DOI |
| 3.24 | P1 | Validade da comparação de latências | ✅ | IV-C, Tabela VII | nada |
| 3.25 | P0 | Metodologia energética | ✅ | III-A, IV-C | nada |
| 3.26 | P0 | Verificação dos valores de energia | ✅ | IV-C | nada |
| 3.27 | P1 | Comparação energética normalizada | ✅ | IV-C | nada |
| 3.28 | P0 | Consistência da avaliação por cenário | ✅ | III-E, IV-D, Tabela VIII | nada |
| 3.29 | P2 | Exclusão de D5 | ✅ | Tabelas II, VIII | nada |
| 3.30 | P0 | Interpretação da degradação | ✅ | IV-D, Tabela IX | nada |
| 3.31 | P1 | **Experiência de retorno ao regime nominal** | ✅ (offline) | IV-E | opcional: gravação física D0→D2→D0 |
| 3.32 | P3 | Texto duplicado | ✅ | IV-D | nada |
| 3.33 | P1 | Mensagem das conclusões | ✅ | V | nada |
| 3.34 | P2 | Organização das ameaças à validade | ✅ | V-A | nada |
| 3.35 | P2 | Priorização do trabalho futuro | ✅ | V-B | nada |
| 3.36 | P2 | IEC 61508 / SIL 2 | ✅ | V-B | nada |
| 3.37 | P3 | Referências | ✅ (parcial) ⚠️ | `references.bib` (não está no repositório) | completar [4], acrescentar `ims_dataset` |
| 3.38 | P1 | Relevância industrial dos cenários | ✅ | III-D, IV-G (IMS) | opcional: falha física no ventilador |
| 3.39 | — | **Novo:** mitigação do esquecimento | ✅ | IV-F, Tabela IX | nada |

---

## 3. Comentário a comentário

### 3.1 P1 — Alinhamento do título · 🔁
**Comentário:** o título sugeria uma solução de PdM adaptativa; devia destacar a avaliação experimental.
**O que foi feito:** o título submetido já é *"DriftSense-PdM: Experimental Evaluation of Drift
Detection and Model Adaptation Trade-offs at the Edge"*; responde ao comentário.
**Onde:** título. **Falta:** nada.

### 3.2 P1 — Contribuição principal no resumo · ✅
**Comentário:** explicitar que o estudo investiga o compromisso entre o custo computacional da
adaptação e a preservação da qualidade preditiva.
**O que foi feito:** o resumo foi reescrito (250 palavras). Abre com esse compromisso e retira os
números inválidos (19,3×, 223/503 J, 85,76/58,10/32,78 %). Afirma, por esta ordem:
- uma atualização custa 2,6–6,7 ms e 5–13 mJ, e esse custo depende de se recarregar dados históricos,
  não do mecanismo de ativação (1,24× com o mesmo tamanho de treino);
- a energia da adaptação é < 0,02 % do consumo da placa;
- o modelo estático tem o melhor F1 ponderado (0,79), e os re-treinos só com janelas recentes fazem
  perder o regime nominal no regresso (especificidade 0,43 → 0,00–0,07);
- o gate com âncoras nominais elimina essa perda (0,80 vs 0,79) a 4,2 ms por tentativa;
- na falha real de rolamento (IMS) todas as políticas detetam o defeito 75 h antes da rutura;
- mensagem final: adaptação barata não implica qualidade preservada; validar as atualizações contra
  dados nominais é o fator decisivo.

**Onde:** Abstract. **Falta:** nada.

### 3.3 P0 — Distinção entre concept drift e data drift · 🔁 ✏️
**Comentário:** a definição usava P(X,y), mas as experiências não mostram mudança de P(y|X).
**O que foi feito:**
- A Introdução, o Trabalho Relacionado e as Limitações do PDF submetido já distinguiam P(y|X) de
  P(X); mantiveram-se.
- Retirou-se a frase que contradizia essa distinção ("observe the catastrophic forgetting mechanism
  directly", fim da descrição de A2).
- Os cenários são descritos como mudanças de regime/distribuição das entradas (ΔP(X)), coerente com
  F1–F3 e F8.
- As Limitações dizem que, no protótipo, os rótulos identificam regimes e não falhas verificadas
  (não há concept drift).

**Onde:** I, II-B, III-C, III-D, V-A. **Falta:** nada.

### 3.4 P1 — Questão de investigação · 🔁 ✏️
**Comentário:** formular explicitamente a questão de investigação.
**O que foi feito:**
- A questão já estava na Introdução, com a formulação do professor.
- Apagou-se a frase solta *"The main contributions of this work are as follows:"*, que precedia
  *"The scientific contributions … are threefold"*.
- As conclusões passaram a responder diretamente à questão (3.33).

**Onde:** I, V. **Falta:** nada.

### 3.5 P1 — Contribuições como conhecimento novo · ✅
**Comentário:** as contribuições eram atividades ("implementámos, avaliámos") e não conhecimento;
escrever em parágrafos, sem `itemize`.
**O que foi feito:** parágrafo corrido com três contribuições formuladas como conhecimento:
1. O custo de um re-treino decompõe-se em tamanho do treino, recarga de dados e mecanismo de ativação,
   e é desprezável face ao consumo da placa. Logo, o compromisso relevante é com a qualidade, não com
   a energia.
2. Comparação de alarmes por persistência e por teste KS em mudanças físicas, ruído sintético (30
   realizações) e uma falha verificada, com taxa de deteção, atraso e falsos alarmes em dados
   nominais não vistos.
3. São os dados de treino do re-treino, e não o seu custo, que determinam se o regime nominal se
   preserva. Um gate leve com 20 âncoras nominais (14,8 KB) elimina a perda a 1,73× o custo, sobretudo
   por rejeitar atualizações nocivas.

**Onde:** I. **Falta:** nada.

### 3.6 P1 — Fundamentação da originalidade · 🔁
**Comentário:** comparar criticamente com EdgeFD, Train++ e seleção dinâmica de modelos; a
originalidade deve estar na avaliação integrada.
**O que foi feito:** o Trabalho Relacionado submetido já faz essa comparação (EdgeFD em GPU RTX 3090;
energia do Train++ estimada a partir de especificações; OMS-MAB em benchmarks) e assenta a
originalidade na avaliação integrada. Atualizou-se a descrição do que este trabalho mede: energia por
atualização (em vez de "campanha"), falsos alarmes e falha verificada.
**Onde:** II-A, II-B. **Falta:** nada.

### 3.7 P2 — Fundamentação do research gap · ⚠️
**Comentário:** a lacuna é demasiado genérica; acrescentar referências sobre avaliação energética de
Edge AI, adaptação online e PdM industrial, separando o que já foi demonstrado do que falta.
**O que foi feito:** não posso escolher referências que não li. Deixei um `% TODO` no fim do 4.º
parágrafo da Introdução. Candidatos reais a verificar antes de citar:
- J. Lu et al., "Learning under Concept Drift: A Review", *IEEE TKDE* 31(12), 2019 (taxonomia de drift);
- J. Gama et al., "A Survey on Concept Drift Adaptation", *ACM Computing Surveys* 46(4), 2014;
- S. Rabanser, S. Günnemann, Z. Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting
  Dataset Shift", *NeurIPS* 2019 (testes KS univariados para deteção de shift, diretamente ligado ao DET2).

Sugestão de conteúdo para o parágrafo:
- **Já demonstrado:** algoritmos de deteção/adaptação; treino em dispositivo TinyML com energia estimada.
- **Em aberto:** energia medida + qualidade preditiva da adaptação num nó edge físico, com avaliação do
  regresso ao nominal.

**Onde:** I (`% TODO (authors, P2 research gap)`). **Falta:** escolher e acrescentar as referências.

### 3.8 P2 — Rigor da Tabela I · ✏️ ⚠️
**Comentário:** não agregar referências numa linha; verificar cada classificação; a coluna de
forgetting não é equivalente a adaptação a drift.
**O que foi feito:**
- A tabela submetida já tem uma linha por trabalho.
- A última coluna passou a chamar-se *"Knowledge Retention (distinct from drift adaptation)"*.
- A linha "This work" foi atualizada: âncoras nominais + gate (IV-F), retenção avaliada pelo regresso
  ao nominal (IV-E), energia por atualização medida, verificação externa com o IMS.

**Onde:** Tabela I (`% TODO (authors, P2 Table I)`).
**Falta:** confirmar cada célula diretamente nos artigos citados (não os li).

### 3.9 P2 — Caracterização do ambiente experimental · ✅
**Comentário:** RAM, SO, CPU, condições de execução e o que entra nas medições de energia.
**O que foi feito:** verificado no Pi e escrito no artigo:
- Raspberry Pi 5 com 8 GB, BCM2712 4× Cortex-A76 até 2,4 GHz;
- Raspberry Pi OS 64-bit (imagem de 2025-12-04, Debian 13, kernel 6.12.75), governor `ondemand`
  (frequência dinâmica 1,5–2,4 GHz), ventoinha PWM ligada ao conector do Pi com o controlo de fábrica,
  sem outra carga;
- Python 3.13.5, NumPy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0;
- benchmarks fixados ao núcleo 3; CPU entre 53 e 61 °C, sem throttling (`vcgencmd get_throttled` = 0x0);
- o FNB58 está entre a fonte de 5,1 V e a entrada USB-C do Pi, por isso mede a placa inteira (SoC,
  memória, PMIC, rede e a ventoinha do Pi); o nó de sensores não estava ligado durante a campanha;
- os resultados vêm da repetição (replay) no Pi dos registos gravados, para todas as estratégias
  processarem os mesmos dados; isto ficou dito em III-A.

**Onde:** III-A (Edge Computing Node e Observability Node). **Falta:** nada.

### 3.10 P3 — Clarificação da arquitetura · ⚠️
**Comentário:** tornar explícitos os fluxos de dados e de controlo e onde corre cada operação.
**O que foi feito:** não posso editar o desenho (`figures/driftsense.drawio.pdf` não está no
repositório). Especificação para redesenhar:
- **Faixas (uma por dispositivo):** Nicla Sense ME (amostragem) → Portenta C33 (aquisição, série a
  115200) → Raspberry Pi 5 (janelas + features → inferência OC-SVM → DET1/DET2 → re-treino) →
  PC de monitorização. O FNB58 na linha de alimentação do Pi.
- **Setas contínuas = dados:** amostras ~1,9 Hz → janelas de 20 com passo 10 → vetores de 26
  features → previsões.
- **Setas tracejadas = controlo:** alarme → lockout → re-treino; temporizador → re-treino A1; novo
  modelo → inferência.
- **Cores por bloco:** aquisição / inferência / deteção de drift / atualização do modelo.

**Onde:** Fig. 1 (`% TODO (authors, P3)`). **Falta:** redesenhar a figura.

### 3.11 P0 — Frequência de amostragem e validade das características · ✅
**Comentário:** 2 Hz não permite observar vibrações de máquinas rotativas; justificar e dizer o que as
features representam; idealmente avaliar a frequência superior.
**O que foi feito:**
- **Taxas reais medidas nos registos:** 1,84–1,91 Hz, e 1,36 Hz nos cenários derivados de D2 (com
  falhas de 9, 68 e 172 s); timestamps com resolução de 1 s.
- **O que as features representam:** com Nyquist ≤ 1 Hz não representam frequências do rotor, das pás
  ou dos rolamentos. Representam grandezas quase estáticas: projeção da gravidade em cada eixo
  (inclinação, montagem), deriva de offset do sensor, movimento estrutural lento, temperatura e
  humidade. Ex.: as médias por eixo derivam até 15 LSB (≈ 3,7 mg) dentro do próprio D0.
- O artigo diz explicitamente que avalia monitorização de condição e gestão de alterações de
  distribuição, não diagnóstico de falhas por vibração.
- **Avaliação a alta frequência:** o mesmo pipeline (Algoritmo 1, mesmos parâmetros) foi corrido nos
  dados de vibração a 20,48 kHz do IMS, com falha real (ver 3.38 e IV-G).

**Onde:** III-B ("Sampling rate and physical interpretation"); IV-G.
**Falta (opcional):** repetir D0/D2 a ≥ 400 Hz no Nicla (o BHI260AP suporta).

### 3.12 P2 — Justificação das características espectrais · ✅
**Comentário:** mostrar que as features espectrais discriminam os regimes (distribuições ou ablação).
**O que foi feito:** separabilidade por feature (KS, Cohen's d) e ablação do OC-SVM por grupo de
features (AUC por cenário; teste = 24 janelas de D0 + 119 de cada cenário).
**Resultados:**
- As 3 frequências de pico separam pouco sozinhas (KS ≤ 0,36; AUC média 0,62), porque com resolução
  de 0,1 Hz em [0,1; 1,0] Hz só tomam poucos valores.
- São o único grupo que deteta D3 (AUC 0,72, contra 0,19 só com features temporais). Retirá-las baixa
  a AUC média de 0,76 para 0,72.
- Temperatura/humidade dominam D1/D4 mas prejudicam D2/D5 (AUC 0,73 → 0,90 quando retiradas), porque
  o nominal deriva.
- Também se corrigiu a matemática de III-B para corresponder ao código (F9): FFT sem janela, pico
  excluindo DC, sem potência espectral.

**Onde:** III-B (descrição das features); IV-A, Tabela IV (ablação).
**Ficheiros:** `revision/features/ablation_auc.csv`, `separability_by_group.csv`. **Falta:** nada.

### 3.13 P2 — Justificação dos parâmetros dos detetores · ✅
**Comentário:** justificar P = 10, α = 0,001, lockout = 50, avaliar a sensibilidade e explicar os
buffers do KS e a escolha da feature.
**O que foi feito:**
- **Origem dos parâmetros:** fixados a priori; a sensibilidade foi avaliada a seguir sobre as
  streams de retorno ao nominal (10 realizações para D3/D5).
- **Buffers do KS:** compara os AccX_RMS das últimas 20 janelas com os de todas as janelas nominais de
  treino.
- **Feature monitorizada:** AccX_RMS, fixa a priori; não há critério de "maior variância" (no D0
  seria AccZ_Min).

**Resultados:**
- P ≤ 3 e N_test ≤ 10 geram falsos alarmes em dados nominais.
- P ≥ 10 falha o D3 na maioria das realizações; P = 5 detetou tudo sem falsos alarmes.
- O DET2 deteta tudo para α entre 10⁻⁴ e 5·10⁻²; o atraso cai de 27,6 para 9,2 janelas.
- O lockout não muda a deteção, mas limita o número de re-treinos: lockouts maiores dão menos
  atualizações e F1 mais alto.
- Não se mudaram os parâmetros depois de ver os resultados, para não ajustar ao conjunto de teste.

**Onde:** III-C (Temporal Lockout and Parameter Choice); IV-B, Tabela VI.
**Ficheiro:** `revision/sensitivity/blocked/sensitivity_summary.csv`. **Falta:** nada.

### 3.14 P1 — Comparabilidade das estratégias A1 e A2 · ✅
**Comentário:** A1 e A2 diferem no mecanismo de ativação e na quantidade de dados; separar os efeitos
com buffers de igual dimensão.
**O que foi feito:** três experiências no Pi:
1. **Micro-benchmark com N igual:** 200 repetições por condição, núcleo fixo, ordem aleatória.
2. **Replay fatorial 2×2:** ativação (periódica / por deteção) × dados de treino (D0+buffer / buffer).
3. **Energia por atualização com N igual:** FNB58, 5 rondas de 30 s por condição, contra a linha de
   base em repouso.

**Resultados:**

| Atualização | N | Mediana | Energia incremental |
|---|---|---|---|
| A2, buffer | 20 | 2,55 ms | 5,07 mJ |
| A2, buffer com N igual a A1 | 139 | 2,86 ms | 5,95 mJ |
| A1, D0 + buffer em memória | 139 | 3,55 ms (1,24×) | 7,38 mJ |
| A1, D0 lido do disco (original) | 139 | 6,65 ms (2,32×) | 12,93 mJ |

- Passar de 20 para 139 vetores só acrescenta 12 %.
- No 2×2 o custo por atualização segue os dados de treino (D0+buffer ≈ 3,1 ms, buffer ≈ 2,55 ms),
  não a ativação. A ativação define o número de atualizações (2,0 vs 0,92 por stream).
- **Conclusão:** a vantagem de A2 vem de fazer menos atualizações e de não recarregar o histórico,
  não do mecanismo em si.

**Onde:** III-C (variantes A1-buf e A2-hist); IV-C, Tabela VII.
**Ficheiros:** `adaptation_benchmark/summary.csv`, `stream_factorial/latency_summary.csv`,
`energy_analysis/markers/energy_per_condition.csv`. **Falta:** nada.

### 3.15 P0 — Afirmação prematura sobre catastrophic forgetting · ✅
**Comentário:** desativar o Validation Gate não permite "observar diretamente" o esquecimento;
reformular como hipótese e testar com regresso ao regime original.
**O que foi feito:**
- Retirou-se a frase "observe the catastrophic forgetting mechanism directly". O texto diz agora que,
  na comparação principal, o gate está desligado para medir o efeito sem restrições, e que depois é
  ligado como mitigação.
- A hipótese foi testada com a experiência de retorno ao nominal (3.31): a perda do regime nominal é
  medida, não inferida.
- O texto fala em "perda do regime nominal após re-treino só com o buffer" (o que foi medido), e usa
  "forgetting" só no sentido operacional.
- O parágrafo de II-B que dizia que o esquecimento era "plausível mas não demonstrado" foi
  substituído por uma remissão para as experiências IV-E e IV-F.

**Onde:** II-B (último parágrafo), III-C (Strategy A2), IV-E. **Falta:** nada.

### 3.16 P2 — Coerência do algoritmo de adaptação · ✅
**Comentário:** clarificar o estado dos detetores e do lockout (inicialização, atualização, fim), se
DET1 e DET2 correm em simultâneo, e o que acontece com o buffer incompleto.
**O que foi feito:** o Algoritmo 1 foi substituído pelo que o código executa (`simulate()` em
`revision_analyses.py`), já com as variantes e o gate. Texto que o acompanha:
- DET1 e DET2 são avaliados em corridas separadas, nunca em conjunto.
- O lockout começa a 0, passa a L = 50 após cada alarme aceite e decrementa uma vez por janela;
  durante o lockout os alarmes são descartados e o contador de persistência é reposto após cada alarme.
- O A2 só re-treina com o buffer cheio (B = 20); alarmes anteriores ficam registados mas não mudam o
  modelo.
- O A1 re-treina a cada 50 janelas com treino nominal + buffer, independentemente dos detetores.
- Todos os resultados do artigo foram produzidos com este algoritmo. A versão antiga (uma única
  adaptação, sem lockout) já não é usada.

**Onde:** III-C, Algoritmo 1 e parágrafo seguinte. **Falta:** nada.

### 3.17 P2 — Reprodutibilidade das perturbações · ✅
**Comentário:** detalhe quantitativo dos cenários (temperatura inicial, variação, duração; RPM
observadas em vez de PWM; duração ou número de janelas).
**O que foi feito:** a nova Tabela II foi calculada a partir dos registos brutos.

| Cen. | Construção (verificada) | Duração | f efetiva | Temp. início → fim | AccZ média ± dp (LSB) |
|---|---|---|---|---|---|
| D0 | nominal, 50 % PWM | 653 s | 1,84 Hz | 19,7 → 19,1 °C | 1074,1 ± 7,0 |
| D1 | rampa térmica com secador | 632 s | 1,91 Hz | 21,2 → 36,6 °C | 1226,6 ± 9,3 |
| D2 | degrau para 75 % PWM | 888 s | 1,36 Hz | 19,1 → 19,6 °C | 1085,7 ± 13,2 |
| D3 | D0 + ruído (σ = 0,15·dp), sem bias | = D0 | — | = D0 | 1074,1 ± 7,1 |
| D4 | acelerações de D2 + temp./hum. de D1 | = D2 | — | 21,2 → 36,6 °C | 1085,7 ± 13,2 |
| D5 | D2 + ruído (σ = 0,15·dp), sem bias | = D2 | — | = D2 | 1085,7 ± 13,4 |

- Todos têm ≈ 1204 amostras e 119 janelas.
- A velocidade do ventilador **não foi medida**, por isso só se reporta o PWM comandado (dito na legenda).
- O texto explica como D3/D5 são gerados (ruído por eixo, antes da extração, sem bias) e que D4 é uma
  combinação lógica.

**Onde:** III-D, Tabela II. **Ficheiro:** `revision/scenarios/scenarios.csv`. **Falta:** nada.

### 3.18 P1 — Independência dos ensaios experimentais · ✅ (parcial)
**Comentário:** uma única sequência e uma semente fixa limitam a robustez; fazer ensaios
independentes e esclarecer a estabilização entre cenários.
**O que foi feito:**
- 30 realizações independentes do ruído (sementes 1000–1029) para D3 e D5, regeneradas a partir dos
  dados brutos, com um extrator de features verificado contra o original.
- D1/D2/D4 têm uma gravação física cada e são reportados como ensaios únicos (sem barras de erro).
- Verificado nos registos: os cenários foram gravados no mesmo dia (D0 19:38–19:49, D2 20:00–20:15,
  D1 20:31–20:42), sem período de estabilização; o D1 começou 2 °C acima do fim de D2. Isto está
  escrito no artigo.

**Onde:** III-D (último parágrafo), IV-B.
**Falta (opcional, laboratório):** ≥ 3 sessões por cenário físico em dias diferentes, com
estabilização (p. ex. 10 min a 50 % PWM).

### 3.19 P1 — Validação cronológica e ausência de data leakage · ✅
**Comentário:** documentar proporções treino/teste, cenários em cada conjunto, dados do
StandardScaler, e garantir que hiperparâmetros e normalização não usam o teste.
**O que foi feito:**
- Nova secção III-E "Evaluation Protocol" com tudo isto:
  - **Avaliação estática:** D0 dividido cronologicamente 80/20 (95 treino / 24 teste) antes de
    qualquer ajuste; scaler e modelos só no treino; D1–D5 = 5 × 119 janelas alteradas.
  - **Avaliação em stream:** divisão "blocked" de D0 (blocos intercalados de 12 janelas com janelas
    de guarda), para nenhuma janela de teste partilhar amostras com o treino; o cronológico 60/20/20
    fica como verificação.
  - Hiperparâmetros do OC-SVM (ν = 0,05, γ = auto) fixados a priori.
- **Problema F12 declarado:** a escolha do OC-SVM entre os três modelos foi feita no conjunto de teste.
- **Verificação nova (`model_selection_nominal.py`):** repeti a escolha só com as 95 janelas de treino
  de D0, com validação cruzada em blocos e AUC contra desvios sintéticos.

| Modelo | AUC média (só nominal) | F1 pond. no teste (critério antigo, não usado) |
|---|---|---|
| OC-SVM ν = 0,05, γ = auto | **0,657** | 0,898 |
| Isolation Forest | 0,653 | 0,177 |
| LOF | 0,635 | 0,740 |

- **Leitura:** o OC-SVM continua em 1.º, mas a margem sobre o IF (0,004 ± 0,055 entre folds) é um
  empate. A grande diferença no teste vem dos limiares de operação, não da capacidade de ordenar as
  janelas. O artigo diz isto e mantém a declaração do F12.
- Com só 119 janelas nominais, não era viável um conjunto de validação separado.

**Onde:** III-E; IV-A (parágrafo a seguir à Tabela III, coluna nova da Tabela III).
**Ficheiros:** `revision/model_selection/`. **Falta:** nada.

### 3.20 P0 — Verificação das métricas da Tabela III · ✅
**Comentário:** F1 0,926 e especificidade 0,417 parecem inconsistentes; recalcular a partir das
previsões e mostrar o suporte de cada classe e as matrizes de confusão.
**O que foi feito:**
- Recalculado a partir das previsões (`recompute_baseline_metrics.py`).
- A linha do OC-SVM no PDF correspondia a ν = 0,01, γ = scale, mas o texto e todo o código de
  adaptação usam ν = 0,05, γ = auto. A tabela usa agora ν = 0,05 / auto: TP 526, FN 69, FP 14, TN 10;
  P 0,974, R 0,884, Spec 0,417, FPR 0,583, F1 0,927, Macro-F1 0,561, F1 pond. 0,898.
- A tabela mostra TP/FN/FP/TN por modelo e o suporte (24 nominais / 595 alterados).
- **Explicação no texto:**
  - o desequilíbrio (24 vs 595) faz a precisão e o F1 ponderado serem dominados pela classe alterada;
  - a especificidade baixa não é erro: as 24 janelas de teste são os últimos 2 min de D0, já
    derivados (F8);
  - IC 95 % da especificidade = 0,22–0,63.
- Também se corrigiu o texto que dizia "γ = scale".

**Onde:** IV-A, Tabela III. **Ficheiro:** `table3_recomputed/`. **Falta:** nada.

### 3.21 P1 — Robustez da deteção e falsos alarmes · ✅
**Comentário:** número de alarmes verdadeiros e falsos, taxa de falsos alarmes por unidade de tempo,
proporção de alterações detetadas; atenção aos 30 alarmes DET2 em D0.
**O que foi feito / resultados:**
- **Deteção:** o DET2 deteta todas as alterações; o DET1 deteta todas exceto D3, que só apanha em 5
  das 30 realizações.
- **Falsos alarmes em dados nominais não vistos:** 0 com os dois detetores no protocolo blocked
  (85 janelas ≈ 7,8 min; limite superior a 95 % = 29/h); 1 do DET1 no cronológico.
- **Os "30 alarmes DET2 em D0" explicados:** no protocolo antigo (dentro da amostra, sem lockout)
  contam-se 18 com α = 10⁻³ e 33 com α = 0,01 (valor que estava na config). Vêm da deriva do próprio
  D0, não de ruído.
- O artigo diz que ≈ 8 min de nominal não chegam para calibrar uma taxa de falsos alarmes.
- No IMS (falha real): 0 alarmes DET1 e 1 alarme DET2 (0,37/dia) em 65 h antes da falha.

**Onde:** IV-B, Tabela V; IV-G.
**Ficheiros:** `stream_return_to_nominal/{blocked,chrono}/false_alarms.csv`, `detector_delays.csv`.
**Falta (opcional):** gravar 1–2 h de funcionamento nominal para calibrar a taxa.

### 3.22 P1 — Validade estatística das repetições · ✅
**Comentário:** as 5 repetições são idênticas (mesma sequência, mesma semente); fazer experiências
independentes e reportar média, desvio-padrão e IC.
**O que foi feito:**
- Apagou-se "five deterministic repetitions … σ = 0.0" e a Fig. 2 antiga.
- O texto diz que repetir um replay determinístico não é um ensaio independente.
- Atrasos (janelas de ≈ 5,5 s):
  - D3 (30 realizações): DET1 111,4 ± 14,2 (só 5/30 detetados); DET2 101,0 ± 0,0;
  - D5 (30 realizações): DET1 17,7 ± 0,9; DET2 6,6 ± 0,5;
  - D1/D2/D4 (ensaio único): DET1 9/16/9; DET2 9/7/7.
- O dp = 0 do DET2 em D3 acontece porque dispara na deriva tardia do próprio D0 (que o D3 repete) e
  não no ruído; está em nota de rodapé.

**Onde:** IV-B, Tabela V. **Falta:** nada.

### 3.23 P2 — Disponibilização dos registos experimentais · ✅ ⚠️
**Comentário:** guardar e disponibilizar registos, anotações de início das alterações e scripts.
**O que foi feito:**
- Todas as previsões por janela, alarmes, atualizações e registos de potência estão guardados, com
  índice em `results/driftsense_dataset/metrics/revision/README.md`.
- O instante de início de cada alteração fica registado em cada stream.
- `requirements.txt` com as versões exatas.

**Onde:** III-A (`% TODO (authors, P2 records)`).
**Falta:** decidir publicar o repositório (GitHub/Zenodo com DOI) e preencher a frase
*"Data, scripts and all per-window predictions are available at [DOI]."*

### 3.24 P1 — Validade da comparação de latências · ✅
**Comentário:** o 19,3× precisa do número de atualizações e da dimensão dos treinos; separar a
latência de uma atualização do custo acumulado; percentis e memória.
**O que foi feito:**
- **Tabela VII:** custo de uma atualização com N, mediana [p95, p99], energia e memória.
- **Por stream:** A1 faz 2,0 atualizações e A2 0,92; custo acumulado ≈ 13,3 ms (A1 do disco),
  ≈ 7,1 ms (A1 em memória), ≈ 2,3 ms (A2).
- **Memória:** pico Python < 0,31 MiB (tracemalloc, limite inferior); processo < 186 MiB RSS.
- **O 19,3× foi retirado:** comparava o total de um stream (≈ 2 atualizações de A1 com leitura do
  disco) com uma única atualização de A2, medidos com cargas diferentes.

**Onde:** IV-C, Tabela VII. **Ficheiros:** `adaptation_benchmark/summary.csv`, `metadata.json`.
**Falta:** nada.

### 3.25 P0 — Clarificação da metodologia energética · ✅
**Comentário:** frequência do medidor, intervalos de integração, duração, componentes medidos;
separar o consumo total do incremental da adaptação.
**O que foi feito:** nova campanha com marcadores de tempo (`energy_benchmark.py` no Pi,
`power_meter_fnirsi.py` no PC):
- **Medidor:** FNB58 a 98,2 Hz efetivos (143 156 amostras, 24,3 min, sem reconexões).
- **Blocos:** cada operação repetida em blocos fixos de 30 s, ordem aleatória em 5 rondas, separados
  por 20 s de repouso e precedidos de 60 s de repouso.
- **Alinhamento:** relógios do Pi e do PC alinhados (desvio < 0,2 s, verificado nas 25 transições de
  potência); cortam-se 2 s em cada extremo dos blocos.
- **Integração:** Σ P/f_s, verificada por trapézios.
- **Separação total/incremental:** distingue-se a potência total da placa da potência incremental
  (acima da média dos blocos de repouso vizinhos). Energia por operação = energia incremental do
  bloco ÷ número de operações.
- **Componentes medidos (autores, 2026-12-03):** as medições das estratégias (os registos antigos
  A0/A1/A2 e a campanha nova) foram feitas só com o Raspberry Pi. Durante a gravação de cada cenário
  de drift também foi medida a energia do sistema completo (ventoinha + bateria auxiliar da
  ventoinha, Portenta C33 + Nicla Sense ME, Raspberry Pi), mas **esses ficheiros não estão no
  repositório nem neste PC** (procurados a 2026-12-03).

**Onde:** III-A (o que é medido); IV-C (2.º parágrafo). **Falta:** encontrar os registos de energia
por cenário (Pi, PC Windows que fazia o logging, pen/cloud) e decidir se entram no artigo.

### 3.26 P0 — Verificação dos valores de energia · ✅
**Comentário:** 223 J em 6005 s dá 0,037 W, incompatível com um Pi 5; verificar registos e retirar
a redução de 55,5 %.
**O que foi feito:**
- **Registos originais verificados:**

| Registo | Duração | Potência média | Energia |
|---|---|---|---|
| A0 | 47,6 s | 4,68 W | 223,3 J |
| A1 | 96,9 s | 5,19 W | 503,2 J |
| A2 | 43,5 s | 5,14 W | 223,7 J |

- Os valores de energia estavam certos, mas integravam registos de durações diferentes. O 0,037 W
  vinha dos 6005 s, que resultam do erro das 1200 janelas (F5).
- A redução de 55,5 % e a Fig. 4 foram retiradas e substituídas pela medição controlada.

**Onde:** IV-C (3.º parágrafo). **Ficheiro:** `energy_analysis/legacy/energy_legacy_summary.csv`.
**Falta:** nada.

### 3.27 P1 — Comparação energética normalizada · ✅
**Comentário:** potência média, energia por atualização e consumo acumulado em campanhas de duração
igual, relacionados com a qualidade preditiva.
**O que foi feito / resultados:**
- **Potência:** a placa consome 3,21 W em repouso (dp 0,12 W) e ≈ 5,2 W com um núcleo ocupado. A
  potência incremental (≈ 2,0 W) é igual para todas as operações, por isso a energia acompanha o tempo.
- **Por hora (720 janelas):** a adaptação acrescenta no máximo 0,19 J/h (A1 do disco) aos 1,9 J/h de
  inferência, contra 11,5 kJ/h de repouso, ou seja < 0,02 % em todas as estratégias.
- **Relação com a qualidade:** as diferenças de energia são desprezáveis face às diferenças de
  qualidade (F1 pond. 0,66–0,80; especificidade no regresso 0,00–0,61), que dominam o compromisso.

**Onde:** IV-C (último parágrafo). **Ficheiro:** `energy_analysis/markers/energy_projection_per_hour.csv`.
**Falta:** nada.

### 3.28 P0 — Consistência da avaliação por cenário · ✅
**Comentário:** como foram calculadas as métricas por cenário (sobretudo D0, só nominal); classe
positiva; consistência de D4 com a Fig. 5.
**O que foi feito:**
- **Definição única:** classe positiva = regime alterado; cada cenário é testado junto com as mesmas
  24 janelas nominais de teste. Em D0 sozinho só a especificidade/FPR está definida.
- **Nova Tabela VIII (A0 por cenário):** F1 pond. D1 0,885, D2 0,860, D3 0,528, D4 0,885, D5 0,872,
  global 0,898.
- **A Fig. 5 foi retirada (F6):** mostrava 1000 + 1000 janelas para D4, que só tem 119. Ficaram as
  contagens reais em texto: stream blocked de D4 com DET1, TP/FN/FP/TN = 119/0/19/24 (A0),
  105/14/28/15 (A2), 82/37/13/30 (A2-hist).

**Onde:** III-E; IV-D, Tabela VIII. **Ficheiro:** `revision/a0_per_scenario/`. **Falta:** nada.

### 3.29 P2 — Justificação da exclusão do cenário D5 · ✅
**Comentário:** a exclusão de D5 não estava justificada.
**O que foi feito:** D5 existia (F2) e está agora em todas as tabelas e experiências. A frase que o
excluía foi apagada.
**Onde:** Tabelas II e VIII, e todas as análises em stream. **Falta:** nada.

### 3.30 P0 — Interpretação da degradação do desempenho · ✅
**Comentário:** explicar porque é que a adaptação prejudica, decompor por cenário e por classe, com
as mesmas streams e métricas para todas as estratégias, e dizer quando a adaptação ajuda.
**O que foi feito:** todas as estratégias correm exatamente sobre as mesmas streams (nominal →
alteração → nominal), decompostas por classe e por cenário (Tabela IX).
**Resultados (DET1, média dos cenários):**

| Estratégia | F1 pond. | Recall alterado | Espec. no regresso |
|---|---|---|---|
| A0 (estático) | 0,788 | 0,876 | 0,429 |
| A1 (histórico + buffer) | 0,675 | 0,670 | 0,610 |
| A1-buf | 0,712 | 0,845 | 0,061 |
| A2 (buffer) | 0,697 | 0,827 | 0,072 |
| A2-hist | 0,702 | 0,714 | 0,562 |

**Explicação no artigo:**
- **Porque perde a adaptação:** o modelo estático já deteta bem as alterações (recall 0,88), e
  re-treinar passa a classificar o novo regime como normal (recall 0,67–0,85).
- **O fator decisivo são os dados do re-treino.** Só com janelas recentes, perde-se o nominal no
  regresso (0,06–0,07). Mantendo o histórico nominal, preserva-se (0,56–0,61, acima dos 0,43 de A0).
- **Quando ajuda / quando prejudica:** a adaptação ajuda a reconhecer o nominal depois de uma mudança
  e prejudica a deteção da própria mudança.
- No protocolo cronológico todos os modelos rejeitam o D0 seguinte (deriva do D0), por isso esse
  protocolo não isola o efeito da adaptação.
- Nota: o replay antigo (`stream_factorial/quality.csv`) avaliava janelas de D0 usadas no treino e
  foi substituído.

**Onde:** IV-D, Tabela IX. **Ficheiros:** `stream_return_to_nominal/blocked/`. **Falta:** nada.

### 3.31 P1 — Experiência de retorno ao regime nominal · ✅ (offline)
**Comentário:** sequência D0 → alteração → adaptação → regresso a D0, medindo o nominal antes e depois.
**O que foi feito:**
- Para cada cenário, estratégia e detetor: D0_pré → Dk → D0_pós (30 realizações para D3/D5).
- O D0 é dividido em blocos intercalados com janelas de guarda, para as janelas de teste não
  partilharem amostras com o treino (verificado).

**Resultados:**
- Só com as 20 janelas recentes, a especificidade no regresso cai de 0,43 (A0) para 0,00–0,19 nos
  cenários físicos (0,00 para A2).
- Incluindo o treino nominal no re-treino, fica em 0,48–0,71.
- Como a única diferença entre as variantes é haver dados nominais no treino, a degradação vem da
  perda do regime nominal ("forgetting" no sentido operacional), não do custo nem do gatilho.
- **Limitação dita no artigo:** o regresso é construído com janelas da mesma gravação, não gravado
  fisicamente depois da alteração.

**Onde:** IV-E. **Ficheiro:** `stream_return_to_nominal/blocked/return_to_nominal.csv`.
**Falta (opcional, ≈ 30 min de laboratório):** gravar D0 → D2 → D0 numa sessão contínua.

### 3.32 P3 — Eliminação de texto duplicado · ✅
**Comentário:** um parágrafo repetia a discussão de catastrophic forgetting e replay buffers.
**O que foi feito:**
- Apagados os dois parágrafos repetidos de IV-D ("Catastrophic forgetting represents a plausible
  hypothesis…" e "These results document lower reported aggregate…").
- O espaço foi usado para a análise de 3.30, a experiência de 3.31 e a mitigação de 3.39.

**Onde:** IV-D. **Falta:** nada.

### 3.33 P1 — Reforçar a mensagem científica das conclusões · ✅
**Comentário:** destacar que reduzir o custo da adaptação não garante qualidade, ligar à necessidade
de validação das atualizações e responder à questão de investigação.
**O que foi feito:** o 1.º parágrafo de V foi reescrito:
- **Resposta direta à questão:** neste protótipo, a adaptação eficiente não preservou a qualidade.
  Um re-treino custa 2,6–6,7 ms e ≤ 13 mJ, mas todas as políticas sem proteção tiveram F1 pior
  (0,66–0,71 vs 0,79).
- **Porquê (regresso ao nominal):** re-treinar só com dados recentes descarta o nominal; com
  histórico, preserva-se a 1,24× o custo.
- **O gate com âncoras elimina a perda** (0,80 vs 0,79), mas sobretudo rejeitando atualizações.
- O mesmo padrão confirmou-se na falha real do IMS.
- **Lição:** custo e qualidade da adaptação estão desacoplados; é preciso validação contra dados
  nominais retidos, não atualizações mais baratas.

**Onde:** V (1.º parágrafo). **Falta:** nada.

### 3.34 P2 — Organização das ameaças à validade · ✅
**Comentário:** estruturar por impacto (ambiente físico, representatividade, falhas reais, amostragem,
execuções determinísticas, incerteza energética).
**O que foi feito:** V-A foi reescrita com um bloco por ameaça:
- ambiente físico;
- representatividade dos cenários;
- ausência de falhas reais (no protótipo; a falha verificada é só no IMS, ensaio único, outro sensor);
- frequência de amostragem;
- dados nominais não estacionários e suporte pequeno;
- determinismo e repetições;
- seleção do modelo no teste;
- medição de energia (incluindo que a energia do gate é estimada).

**Onde:** V-A. **Falta:** nada.

### 3.35 P2 — Priorização do trabalho futuro · ✅
**Comentário:** separar melhorias ligadas aos resultados (replay, validação) de extensões
arquiteturais; prioridade = resolver a degradação após adaptação e validar o seu custo.
**O que foi feito:** V-B em dois blocos.
- **Ligado diretamente aos resultados:**
  1. gates que aceitem mudanças benignas (o atual só aceitou 3 de 207);
  2. avaliar a política com gate em gravações físicas nominal → alteração → nominal, numa falha
     física no protótipo e com nominal não estacionário;
  3. gravações nominais longas e aquisição de vibração a alta frequência.
- **Extensões de longo prazo:** BIST, OPC UA/CMMS seguindo a ISO 13374, orquestração de frotas.
- A prioridade do professor (resolver a degradação e validar o custo) foi tratada nesta própria
  revisão: ver 3.39.

**Onde:** V-B. **Falta:** nada.

### 3.36 P2 — Referência a normas e níveis de segurança · ✅
**Comentário:** a IEC 61508 / SIL 2 só como possibilidade futura, sem sugerir conformidade.
**O que foi feito:** retirado "aligning the architecture with ISO 13374 and IEC 61508 (SIL 2)". O
texto diz que a ISO 13374 serve de modelo de organização do processamento e que a IEC 61508 é uma
direção futura possível: o protótipo não teve avaliação de segurança e não reivindica conformidade
com nenhum SIL.
**Onde:** V-B (final). **Falta:** nada.

### 3.37 P3 — Revisão e atualização das referências · ✅ (parcial) ⚠️
**Comentário:** entradas do `references.bib` completas (autores, título, publicação, ano, DOI).
**O que foi feito:** o `references.bib` **não está no repositório**, por isso as correções têm de ser
aplicadas pelos autores. Completei três entradas a partir de registos públicos (confirmar páginas):
- **[10]** B. Sudharsan, P. Yadav, J. G. Breslin, M. I. Ali, "Train++: An Incremental ML Model
  Training Algorithm to Create Self-Learning IoT Devices", *Proc. IEEE UIC*, 2021.
- **[9]** S. Disabato, M. Roveri, "Tiny Machine Learning for Concept Drift", *IEEE Trans. Neural Netw.
  Learn. Syst.*, 2024 (arXiv:2107.14759).
- **[8]** Berkani et al., "Advances in Federated Learning: Applications and Challenges in Smart
  Building Environments and Beyond", *Computers* 14(4), art. 124, **2025**,
  doi:10.3390/computers14040124 (o PDF dizia "Jun 2026").

**Falta:**
- **[4]** "Adaptive embedded machine learning on IoT devices: a review" (IEEE Xplore 11186607): não
  consegui identificar; copiar autores, venue e DOI.
- **[6]** EdgeFD: confirmar a ordem dos autores no arXiv:2310.04704 e acrescentar a venue, se já foi
  publicado.
- Retirar os "accessed: Jun. 14, 2026" das entradas com DOI.
- **Acrescentar a entrada nova `ims_dataset`** (secção 7).

### 3.38 P1 — Relevância industrial dos cenários · ✅
(Este comentário estava numa versão anterior de `comentarios.md`.)
**Comentário:** os cenários não são falhas mecânicas; dizer que o protótipo avalia condition
monitoring e deteção de alterações de distribuição; idealmente acrescentar uma falha física ou dados
industriais com anomalias verificadas.
**O que foi feito:**
1. **Texto:** III-D diz explicitamente que nenhum cenário contém uma falha mecânica física, logo o
   protótipo avalia monitorização de condição e deteção/gestão de alterações de distribuição, não
   diagnóstico de falhas.
2. **Dados industriais com falha verificada:** nova secção IV-G com o **NASA IMS, ensaio 2**. O
   rolamento 1 teve uma falha da pista exterior ao fim de ≈ 7 dias a 2000 rpm; há 984 snapshots de
   1 s a 20,48 kHz, um a cada 10 min.
   - **Entradas:** 13 features temporais e espectrais por snapshot (canal 1).
   - **Rótulos independentes das entradas:** o início da falha é o primeiro snapshot em que a
     amplitude do espetro de envelope na frequência de defeito da pista exterior (BPFO ≈ 236 Hz) e
     duas harmónicas fica > 3 dp acima do 1.º dia durante 6 snapshots seguidos. Isto dá o dia 3,7
     (snapshot 532), 75 h antes do fim, e não muda para limiares de 2–5 dp e sequências de 3–12.
   - **Dois erros do trabalho anterior com o IMS, corrigidos:**
     - os rótulos de `IMS_Bearings/01_feature_engineering.py` eram limiares do RMS, que também é uma
       entrada (rotulagem circular);
     - a taxa real é 20 480 Hz, não 20 000. Com 20 000 a linha da falha aparece em 230,5 Hz; com
       20 480 coincide com a BPFO publicada.
   - **Mesmo Algoritmo 1, mesmos parâmetros**, treino nas primeiras 24 h.
3. **Resultados (Tabela X e Fig. 2):**
   - **Deteção:** os dois detetores detetam a falha pouco depois do início (DET1 1,5 h, DET2 0,5 h),
     75 h antes da rutura.
   - **Falsos alarmes:** em 65 h antes da falha, DET1 não deu nenhum e DET2 deu 1 (0,37/dia).
   - **A falha não foi absorvida** por nenhuma política: recall nas últimas 24 h ≥ 0,97.
   - **O dano volta a ser no nominal:** A1-buf baixa a especificidade pré-falha de 0,80 para 0,37; com
     DET2, o re-treino do A2 disparado pelo único falso alarme baixa-a para 0,62.
   - **O gate rejeitou todas as atualizações**, ficando igual ao modelo estático.
   - **Ressalva no artigo:** é um único ensaio até à falha, com outro sensor e outra taxa de
     amostragem.

**Onde:** III-B (fim), III-D, IV-G, Tabela X, Fig. 2; V-A.
**Ficheiros:** `scripts/driftsense_dataset/ims_validation.py`, `revision/ims_validation/`.
**Falta:**
- acrescentar a entrada `ims_dataset` ao `.bib` (secção 7);
- enviar `paper/figures/ims_stream_column.pdf` com as outras figuras;
- **opcional:** uma falha física no ventilador (p. ex. massa de desequilíbrio numa pá), gravada
  nominal → falha → nominal; serviria também para 3.31.

### 3.39 Novo — Mitigação do esquecimento (âncoras nominais + gate de validação) · ✅
**Porquê:** o professor pede, no trabalho futuro e nas conclusões, mecanismos de validação das
atualizações; decidimos (2026-11-27) implementá-los já.
**O que foi implementado:**
- **Âncoras:** cada re-treino A2 usa as 20 janelas recentes + K = 20 janelas nominais âncora,
  igualmente espaçadas no treino.
- **Gate:** o candidato só substitui o modelo se aceitar ≥ τ = 0,8 das restantes janelas nominais de
  treino (não usadas no ajuste).
- K e τ foram fixados antes de ver resultados.

**Resultados (mesmas streams de 3.31):**

| | F1 pond. | Recall alterado | Espec. no regresso | Atualizações aceites / rejeitadas |
|---|---|---|---|---|
| A0 | 0,788 | 0,876 | 0,429 | — |
| A2 | 0,697 | 0,827 | 0,072 | 2,4 / 0 |
| A2-anchor (sem gate) | 0,663 | 0,702 | 0,341 | 1,8 / 0 |
| A2-gate (sem âncoras) | 0,788 | 0,876 | 0,429 | 0 / 2,3 |
| **A2-anchor-gate** | **0,797** | **0,876** | **0,486** | 0,2 / 2,1 |

- **Proteção:** nunca fica mais de 0,001 abaixo de A0 em nenhum cenário.
- **Custo:** 4,2 ms por tentativa (1,73× o A2; 1,15 ms são a validação) e 14,8 KB de memória.
- **Leitura honesta (está no artigo):**
  - funciona sobretudo rejeitando: só 3 de 207 re-treinos foram aceites, e o ganho sobre A0 vem só
    de D1 (0,915 vs 0,870);
  - âncoras sem gate perdem recall; o gate sem âncoras rejeita tudo;
  - a proteção é robusta (para τ ≥ 0,6 e qualquer K, fica a menos de 0,012 de A0), mas o ganho é
    frágil (só com K = 20);
  - no protocolo cronológico rejeita tudo.
- **Conclusão:** torna a adaptação segura, ainda não benéfica.
- A energia do gate (≈ 8,5 mJ) é estimada pelo tempo, não medida.

**Onde:** III-C (variantes), Algoritmo 1 (linhas do gate), IV-F, Tabela IX (parte de baixo), I
(3.ª contribuição), Abstract, V.
**Ficheiros:** `stream_return_to_nominal/blocked_mitigation/`, `sensitivity/blocked_mitigation/`,
`revision/mitigation_cost/`.
**Falta (opcional):** medir a energia do gate com o FNB58 (bloco extra no `energy_benchmark.py` +
campanha de ≈ 22 min).

---

## 4. Lista do que falta aos autores

Marcas `% TODO` no `main.tex`:
1. **Research gap (3.7):** escolher e citar referências (fim do 4.º parágrafo da Introdução).
2. **Tabela I (3.8):** confirmar cada célula nos artigos citados.
3. **Fig. 1 (3.10):** redesenhar com faixas por dispositivo e setas de dados/controlo.
4. **Registos (3.23):** decidir o repositório/DOI e completar a frase em III-A.
5. **IMS (3.38):** acrescentar `ims_dataset` ao `references.bib`.

Fora do `main.tex`:
6. **`references.bib` (3.37):** aplicar as correções de [8], [9], [10], completar [4] e [6], e
   retirar os "accessed".
7. **Figuras:** enviar `paper/figures/ims_stream_column.pdf` (nova Fig. 2). As figuras antigas
   `atraso_detecao_cenarios.png`, `5c.png`, `consumo_cumulativo.png` e `conf_matrix.png` deixaram de
   ser usadas.
8. **Opcional (laboratório):** gravação física D0 → D2 → D0; falha física no ventilador; sessões
   repetidas em dias diferentes; 1–2 h de nominal; aquisição a ≥ 400 Hz.

---

## 5. Verificações feitas e tamanho do artigo

- **Re-execução completa:** todas as análises foram corridas de novo de raiz (2026-11-27) e os valores
  coincidem com os deste documento (F1 por estratégia, gate, Tabelas V e VIII, energia por
  atualização, sensibilidade). A Tabela III reproduz-se exatamente. Os benchmarks de tempo não
  foram repetidos, porque os tempos variam ligeiramente a cada corrida.
- **Compilação:** compilei o `main.tex` com o `IEEEtran.cls` oficial (com substitutos só para
  `acronym.tex`, `references.bib` e a Fig. 1, que não estão no repositório): sem erros e sem linhas a
  transbordar. Tem 10 páginas sem bibliografia; a versão submetida tinha 9 com bibliografia. O resumo
  tem 250 palavras.
- **Se for preciso cortar** (por ordem de menor perda): a Tabela VI (sensibilidade) pode passar para
  texto; a Tabela IV (ablação) pode reduzir-se a 3 linhas (todas / só temporais / só espectrais); a
  Tabela VIII (A0 por cenário) pode fundir-se com a Tabela III.

---

## 6. Como reproduzir tudo (no Pi)

```bash
source /home/user/projeto/start_env.sh
cd /home/user/projeto/DriftSense-PM/scripts/driftsense_dataset
python recompute_baseline_metrics.py                                   # Tabela III
python model_selection_nominal.py                                      # escolha do modelo só com nominal (~20 s)
python revision_analyses.py scenarios                                  # Tabela II
python revision_analyses.py features                                   # Tabela IV (ablação)
python revision_analyses.py a0                                         # Tabela VIII
python revision_analyses.py stream --seeds 30 --nominal-split blocked  # Tabelas V e IX (~4 min)
python revision_analyses.py stream --seeds 30 --nominal-split chrono   # verificação cronológica
python revision_analyses.py sensitivity --seeds 10 --nominal-split blocked              # Tabela VI (~40 min)
python revision_analyses.py stream --seeds 30 --nominal-split blocked --mitigation      # gate (IV-F)
python revision_analyses.py stream --seeds 30 --nominal-split chrono --mitigation
python revision_analyses.py sensitivity --seeds 10 --nominal-split blocked --mitigation # τ, K
python ims_validation.py                                               # IV-G, Tabela X, Fig. 2 (~40 s)
python benchmark_adaptation_size.py --reps 200 --cpu 3                 # Tabela VII (tempos)
python simulate_stream_factorial.py                                    # replay 2x2
python analyze_energy.py legacy                                        # registos de energia antigos
python analyze_energy.py markers --meter ../../data/driftsense_dataset/energy/energy_campaign_meter.csv \
    --markers ../../results/driftsense_dataset/metrics/energy_campaign/markers.csv
```

**Campanha de energia (precisa do FNB58, ≈ 22 min):**
1. No PC ligado ao medidor: `power_meter_fnirsi.py -o energy_campaign_meter.csv -d 3000 -i 1`.
2. No Pi: `python energy_benchmark.py --rounds 5 --block 30 --idle 20 --cpu 3`.

---

## 7. BibTeX a acrescentar (confirmar antes de usar)

```bibtex
@misc{ims_dataset,
  author       = {Lee, J. and Qiu, H. and Yu, G. and Lin, J. and {Rexnord Technical Services}},
  title        = {{IMS} Bearing Data Set},
  howpublished = {NASA Prognostics Data Repository, NASA Ames Research Center},
  note         = {Center for Intelligent Maintenance Systems, University of Cincinnati},
  year         = {2007}
}
```
Também é habitual citar o artigo original do ensaio: H. Qiu, J. Lee, J. Lin, G. Yu, "Wavelet filter-based
weak signature detection method and its application on rolling element bearing prognostics",
*Journal of Sound and Vibration* 289(4–5), 1066–1090, 2006 (confirmar).

---

## 8. Alterações ao código nesta revisão

| Ficheiro | Alteração |
|---|---|
| `scripts/driftsense_dataset/revision_analyses.py` (novo) | todas as análises offline; estratégias de mitigação (`A2-anchor`, `A2-gate`, `A2-anchor-gate`); opções `--mitigation`, `--anchor-k`, `--gate-tau`, `--nominal-split` |
| `scripts/driftsense_dataset/model_selection_nominal.py` (novo) | escolha do modelo só com dados nominais (3.19) |
| `scripts/driftsense_dataset/ims_validation.py` (novo) | validação no IMS com rótulos independentes (3.38) |
| `scripts/driftsense_dataset/power_meter_fnirsi.py` | ordem de inicialização USB corrigida (a 1.ª campanha tinha gravado 0 amostras); sem reset à saída; reconexão automática; erros de leitura reportados |
| `configs/driftsense_config.yaml` | `alpha_ks` 0,01 → 0,001 (valor adotado) |
| `scripts/driftsense_dataset/master_script.py` | lê a config pelo caminho certo (antes não corria); escreve por omissão em `full_factorial_results_rerun.csv`, para não apagar os resultados da campanha original (`--output` para mudar) |
| `scripts/driftsense_dataset/run_full_pipeline.py` | passa `--output full_factorial_results.csv`, mantendo o comportamento antigo do pipeline |
| `requirements.txt` (novo) | versões exatas do ambiente usado |
| `.gitignore` | ignora `__pycache__/` e `*.pyc`; 5 ficheiros `.pyc` saíram do índice do git (continuam no disco) |
| `results/driftsense_dataset/metrics/revision/README.md` | índice dos ficheiros de resultados |
| `paper/main.tex` | todas as alterações de texto; original em `paper/main_submetido_backup.tex` |
| `paper/figures/ims_stream_column.pdf` (novo) | Fig. 2 (IMS) |
