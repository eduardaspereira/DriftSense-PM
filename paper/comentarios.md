# 
P0 - Correções essenciais antes da submissão — Problemas de validade científica, consistência dos resultados ou afirmações que podem comprometer a aceitação.
P1 - Melhorias científicas de elevado impacto — Alterações que reforçam significativamente as contribuições, os resultados e a competitividade do artigo.
P2 - Melhorias científicas de médio impacto — Aperfeiçoamentos metodológicos, de fundamentação e reprodutibilidade.
P3 -Melhorias de apresentação e revisão editorial — Clareza, organização, figuras, referências e qualidade da escrita.

Primeira fase — P0: corrigir a fundamentação dos conceitos, validar as métricas, esclarecer a metodologia energética e garantir que as conclusões são sustentadas pelos resultados.
Segunda fase — P1: reforçar a contribuição científica, melhorar o desenho experimental e, sempre que possível, realizar experiências adicionais.
Terceira fase — P2 e P3: melhorar a reprodutibilidade, a fundamentação na literatura, as figuras e a apresentação do manuscrito.

Sugestões:
**P1 — Alinhamento do título com os resultados**
O título sugere uma solução de manutenção preditiva adaptativa, mas os resultados apresentados demonstram sobretudo as limitações e os compromissos associados à adaptação dos modelos. Considerem reformular o título para destacar a avaliação experimental de mecanismos de deteção de alterações e adaptação no Edge, evitando sugerir melhorias de desempenho que não foram demonstradas.

**P1 — Contribuição principal no resumo**
O resumo apresenta os resultados quantitativos, mas não evidencia suficientemente qual é a principal contribuição científica do trabalho. Recomendo explicitar que o estudo investiga o compromisso entre o custo computacional da adaptação e a preservação da qualidade preditiva. Este posicionamento poderá tornar o artigo mais interessante para os revisores do INDIN e do ICPS, particularmente enquanto avaliação experimental de um sistema Edge AI.

**P0 — Distinção entre concept drift e data drift**
A definição apresentada de concept drift utiliza uma alteração na distribuição conjunta P(X,y), mas as experiências realizadas não demonstram uma alteração da relação entre as entradas e as classes. É fundamental distinguir concept drift, data drift e alterações do regime operacional. Sugiro rever a terminologia e garantir que as afirmações do artigo são compatíveis com aquilo que foi efetivamente medido.


**P1 — Evidenciar a questão de investigação**
Falta formular explicitamente a questão de investigação que orienta o trabalho. Sugiro enquadrar o artigo em torno da seguinte questão: em que medida estratégias de adaptação computacionalmente eficientes conseguem preservar a qualidade da deteção de anomalias perante alterações das condições operacionais? Esta formulação permite ligar a arquitetura, os mecanismos de adaptação e os resultados experimentais.


**P1 — Diferenciação das contribuições científicas**
As contribuições estão formuladas sobretudo como atividades realizadas: implementação, avaliação e comparação. Recomendo reformulá-las para identificar o conhecimento novo produzido pelo estudo. Em particular, importa destacar o compromisso observado entre latência, energia e qualidade preditiva, bem como as limitações identificadas nas estratégias de adaptação. Deve ficar claro o que este trabalho acrescenta ao estado da arte e não apenas o que foi implementado. 
Não utilizar o \itemize mas coloque um conjunto de pragráfos em texto fluido.

**P1 — Fundamentação da originalidade**
A revisão da literatura necessita de uma comparação mais crítica com os trabalhos existentes. Devem explicar concretamente em que aspetos DriftSense-PdM se diferencia de soluções como EdgeFD, Train++ e métodos de seleção dinâmica de modelos. A utilização de OC-SVM, KS e retreino não constitui, por si só, uma novidade algorítmica. A originalidade deverá ser fundamentada na avaliação integrada do sistema e nas evidências experimentais obtidas.


**P2 — Fundamentação do research gap**
A lacuna científica está identificada de forma demasiado genérica. Recomendo acrescentar referências diretamente relacionadas com avaliação energética de Edge AI, adaptação online e manutenção preditiva em sistemas industriais, distinguindo claramente o que já foi demonstrado do que continua por investigar. A inclusão de trabalhos recentes e comparáveis tornará o posicionamento mais convincente.


**P2 — Rigor da tabela comparativa**
A Tabela I agrega diferentes referências numa mesma linha e utiliza classificações binárias que podem esconder diferenças importantes entre os trabalhos. Recomendo verificar cada classificação diretamente nas publicações e, sempre que possível, apresentar individualmente os trabalhos mais relevantes. A coluna relativa à mitigação de catastrophic forgetting merece especial atenção, pois esta funcionalidade não é necessariamente equivalente à adaptação perante concept drift.


**P2 — Caracterização do ambiente experimental**
Recomendo complementar a descrição do hardware com as características relevantes do Raspberry Pi 5, nomeadamente memória RAM, sistema operativo, configuração do CPU e condições de execução. Estas informações são importantes para a reprodutibilidade dos resultados de latência e consumo energético. Deve também ficar explícito quais os componentes incluídos nas medições de energia.


**P3 — Clarificação da arquitetura**
A figura apresenta adequadamente os principais componentes, mas poderia tornar mais explícitos os fluxos de dados e de controlo. Sugiro distinguir visualmente aquisição, inferência, deteção de alterações e atualização do modelo, identificando também o local onde cada operação é executada. Esta alteração reforçaria a componente de integração de sistemas, especialmente relevante para o IEEE ICPS.

**P0 — Frequência de amostragem e validade das características**
A frequência de amostragem de 2 Hz constitui uma limitação importante para aplicações de manutenção preditiva baseadas em vibrações de máquinas rotativas. Com esta frequência, não é possível observar as componentes vibratórias normalmente utilizadas para diagnóstico mecânico. É necessário justificar tecnicamente esta escolha e explicar quais os fenómenos físicos que as características extraídas conseguem efetivamente representar. Idealmente, deveria ser realizada uma avaliação com uma frequência de amostragem superior.

**P2 — Justificação das características espectrais**
A limitação de Nyquist já está corretamente reconhecida. No entanto, falta demonstrar a utilidade das características espectrais calculadas neste intervalo de frequências. Recomendo acrescentar evidências de que estas características permitem discriminar os regimes operacionais estudados, por exemplo através de uma análise das distribuições das características ou de um estudo de ablação entre características temporais e espectrais.

**P2 — Justificação dos parâmetros dos detetores**
Os parâmetros utilizados nos detetores, nomeadamente P=10, α=0.001 e o período de bloqueio de 50 janelas, não estão suficientemente justificados. Recomendo explicar como foram selecionados e avaliar a sensibilidade dos resultados a diferentes configurações. No caso do teste KS, devem também especificar os tamanhos dos buffers comparados e o critério utilizado para selecionar a característica com maior variabilidade.


**P1 — Comparabilidade das estratégias A1 e A2**
As estratégias A1 e A2 diferem simultaneamente no mecanismo de ativação e na dimensão dos dados utilizados para o retreino. Consequentemente, a diferença de latência observada pode resultar principalmente da quantidade de dados processados. Recomendo explicitar esta limitação e, se possível, acrescentar uma experiência que compare ambas as estratégias com buffers de dimensão equivalente, permitindo separar o efeito do mecanismo de adaptação do efeito do tamanho do conjunto de treino.

**P0 — Afirmação prematura sobre catastrophic forgetting**
A afirmação de que a desativação do Validation Gate permite observar diretamente o mecanismo de catastrophic forgetting não é sustentada pelo protocolo experimental apresentado. A degradação do desempenho após o retreino não demonstra, por si só, esquecimento de conhecimento anteriormente adquirido. Recomendo retirar esta afirmação ou reformulá-la como hipótese, reservando a conclusão para uma experiência específica de retorno ao regime operacional original.

**P2 — Coerência do algoritmo de adaptação**
O algoritmo precisa de clarificar a gestão do estado dos detetores e do período de bloqueio. Em particular, importa indicar como o lockout é inicializado, atualizado e terminado, e se os detetores DET1 e DET2 operam simultaneamente ou são avaliados separadamente. Recomendo também explicitar o comportamento do sistema quando o buffer ainda não contém o número mínimo de observações necessário para o retreino.

**P1 — Comparabilidade das estratégias A1 e A2**
As estratégias A1 e A2 diferem simultaneamente no mecanismo de ativação e na dimensão dos dados utilizados para o retreino. Consequentemente, a diferença de latência observada pode resultar principalmente da quantidade de dados processados. Recomendo explicitar esta limitação e, se possível, acrescentar uma experiência que compare ambas as estratégias com buffers de dimensão equivalente, permitindo separar o efeito do mecanismo de adaptação do efeito do tamanho do conjunto de treino. 
**P2 — Reprodutibilidade das perturbações**
A descrição dos cenários deve incluir maior detalhe quantitativo. Por exemplo, no cenário térmico seria importante indicar a temperatura inicial, o intervalo de variação e a duração da exposição. Para as alterações de PWM, seria útil apresentar as velocidades efetivamente observadas ou medidas, em vez de assumir que a mudança de PWM corresponde a uma alteração específica de RPM. Sugiro acrescentar também a duração ou o número de janelas de cada cenário.

**P2 — Reprodutibilidade das perturbações**
A descrição dos cenários deve incluir maior detalhe quantitativo. Por exemplo, no cenário térmico seria importante indicar a temperatura inicial, o intervalo de variação e a duração da exposição. Para as alterações de PWM, seria útil apresentar as velocidades efetivamente observadas ou medidas, em vez de assumir que a mudança de PWM corresponde a uma alteração específica de RPM. Sugiro acrescentar também a duração ou o número de janelas de cada cenário.

**P1 — Independência dos ensaios experimentais**
A utilização de uma única sequência experimental e de uma semente fixa limita a avaliação da robustez dos mecanismos. Recomendo realizar ensaios independentes, com diferentes realizações de ruído e, idealmente, diferentes condições físicas de funcionamento. Deve ainda ser esclarecido se existe estabilização entre cenários e como é evitada a influência de condições anteriores nos resultados seguintes.

**P1 — Validação cronológica e ausência de data leakage**
A separação cronológica dos dados antes da criação das janelas é uma decisão adequada. Contudo, é necessário documentar as proporções de treino e teste, os cenários incluídos em cada conjunto e os dados utilizados para ajustar o StandardScaler. Recomendo garantir que a seleção de hiperparâmetros e a normalização não utilizam informação do conjunto de teste e explicar como as classes de referência foram construídas.

**P0 — Verificação das métricas da Tabela III**
É essencial verificar a consistência das métricas apresentadas. Por exemplo, o OC-SVM apresenta F1 da classe anómala de 0.926 e Weighted F1 de 0.897, mas também uma especificidade de apenas 0.417 e FPR de 0.583. Estes resultados podem refletir um forte desequilíbrio entre classes, mas exigem uma descrição transparente da distribuição dos exemplos e das matrizes de confusão. Recomendo recalcular todas as métricas diretamente a partir das previsões e apresentar o suporte de cada classe, não apenas o suporte total.

**P1 — Robustez da deteção e falsos alarmes**
A comparação centra-se principalmente no atraso de deteção, mas não caracteriza suficientemente a fiabilidade dos alarmes. O registo de 30 alarmes DET2 durante o cenário nominal D0 merece particular atenção. Recomendo apresentar o número de alarmes verdadeiros e falsos, a taxa de falsos alarmes por unidade de tempo e a proporção de alterações efetivamente detetadas. Estes indicadores são fundamentais para demonstrar a utilidade operacional do sistema.


**P1 — Validade estatística das repetições**
As cinco repetições apresentam resultados idênticos porque utilizam a mesma sequência de dados e as mesmas sementes. Estas execuções não constituem ensaios estatisticamente independentes e não permitem avaliar a variabilidade real dos detetores. Recomendo executar experiências independentes e reportar a distribuição dos atrasos de deteção, incluindo média, desvio-padrão e, quando adequado, intervalos de confiança.

**P2 — Disponibilização dos registos experimentais**
O próprio texto reconhece que os registos dos detetores e as anotações dos instantes de alteração não estão disponíveis para verificação independente. Recomendo organizar e preservar estes dados, bem como os scripts utilizados no cálculo das métricas. Sempre que possível, disponibilizem um repositório com o conjunto de dados, as configurações experimentais e o código de avaliação. Esta medida reforçará significativamente a reprodutibilidade do estudo.

**P1 — Validade da comparação de latências**
O speedup de 19.3× constitui um dos resultados mais interessantes do artigo. No entanto, é necessário apresentar o número de atualizações realizadas por cada estratégia e a dimensão dos respetivos conjuntos de treino. Recomendo distinguir a latência de uma atualização isolada do custo computacional acumulado durante toda a campanha experimental. Seria igualmente útil apresentar os percentis de latência e o consumo de memória, reforçando a avaliação de viabilidade no Edge.

**P0 — Clarificação da metodologia energética**
A metodologia utilizada para calcular a energia precisa de ser descrita com maior rigor. É necessário indicar a frequência de aquisição do medidor, os intervalos de integração, a duração efetiva de cada ensaio e os componentes incluídos na medição. Recomendo distinguir o consumo energético total do sistema do consumo incremental associado às operações de adaptação. Sem esta informação, não é possível avaliar adequadamente a comparação energética entre A0, A1 e A2.

**P0 — Verificação dos valores de energia**
Existe uma inconsistência importante entre a duração estimada da campanha e a energia reportada. Uma energia de aproximadamente 223 J distribuída por 6005 segundos corresponde a uma potência média de apenas 0.037 W, valor incompatível com o consumo normal de um Raspberry Pi 5 em funcionamento. Solicito que verifiquem os registos originais, as unidades e os intervalos efetivamente medidos. A afirmação relativa à redução energética de 55.5% não deverá ser mantida como conclusão robusta enquanto esta questão não estiver resolvida.

**P1 — Comparação energética normalizada**
Mesmo após a validação das medições, a comparação deverá considerar condições experimentais equivalentes. Recomendo apresentar a potência média, a energia por atualização e o consumo energético acumulado para campanhas de duração comparável. Idealmente, devem também relacionar o consumo energético com a qualidade preditiva obtida, permitindo discutir o compromisso entre eficiência computacional e fiabilidade da deteção.

**P0 — Consistência da avaliação por cenário**
É necessário clarificar como foram calculadas as métricas de cada cenário, especialmente em D0, que contém apenas observações nominais. Deve ficar explícito qual é a classe positiva em cada avaliação e se os valores de Precision, Recall e F1 são calculados de forma comparável. Recomendo também verificar a consistência dos resultados de D4 com as matrizes de confusão apresentadas posteriormente na Figura 5, identificando os conjuntos de teste e as classes utilizados em cada caso.

**P2 — Justificação da exclusão do cenário D5**
A exclusão de D5 da avaliação preditiva por cenário não está suficientemente justificada. O facto de incluir uma perturbação estocástica não impede, por si só, a avaliação do desempenho do classificador. Recomendo incluir D5 na comparação ou apresentar uma justificação metodológica mais precisa para a sua exclusão, de modo a manter a coerência entre os cenários analisados.

**P0 — Interpretação da degradação do desempenho**
Este é um dos resultados centrais do artigo: as estratégias adaptativas apresentam valores de Weighted F1 significativamente inferiores aos do modelo estático. É fundamental explicar porque é que a adaptação prejudica o desempenho e quais as implicações para a utilização prática do sistema. Recomendo decompor estes resultados por cenário e por classe, garantindo que as três estratégias são avaliadas exatamente sobre os mesmos dados e com as mesmas métricas. A comparação deve permitir identificar em que condições a adaptação é benéfica ou prejudicial.

**P1 — Experiência de retorno ao regime nominal**
Para investigar efetivamente o catastrophic forgetting, recomendo acrescentar uma experiência cronológica com a sequência D0 → alteração operacional → adaptação → retorno a D0. O desempenho no regime original deverá ser medido antes e depois da adaptação. Esta experiência permitiria distinguir a incapacidade de preservar conhecimento anterior de outros efeitos, como o deslocamento da fronteira de decisão ou a contaminação do conjunto de treino. Considero esta uma das melhorias com maior potencial para reforçar a contribuição científica do artigo.

**P3 — Eliminação de texto duplicado**
Este parágrafo repete praticamente na íntegra a discussão apresentada anteriormente sobre catastrophic forgetting e a utilização de replay buffers. Recomendo eliminar a repetição e utilizar o espaço disponível para aprofundar a análise dos resultados, identificar as causas possíveis da degradação ou discutir as implicações para sistemas industriais.

**P1 — Reforçar a mensagem científica das conclusões**
As conclusões estão prudentes, mas poderiam apresentar com maior clareza a principal aprendizagem científica do estudo. Recomendo destacar que uma redução significativa do custo de adaptação não implica necessariamente a preservação da qualidade preditiva. Esta observação deverá ser relacionada com a necessidade de mecanismos de validação das atualizações e de proteção dos regimes operacionais anteriormente aprendidos. As conclusões devem responder diretamente à questão de investigação formulada na introdução.

**P2 — Organização das ameaças à validade**
Recomendo estruturar as limitações de acordo com o seu impacto na validade dos resultados: limitações do ambiente físico, representatividade dos cenários, ausência de falhas reais, restrições da frequência de amostragem, dependência de execuções determinísticas e incerteza nas medições energéticas. Esta organização permitirá demonstrar uma análise metodológica mais rigorosa e facilitará a avaliação das possibilidades de generalização dos resultados.

**P2 — Priorização do trabalho futuro**
As direções futuras propostas são relevantes, mas bastante abrangentes. Recomendo distinguir as melhorias diretamente relacionadas com os resultados deste estudo, como replay buffers e mecanismos de validação das atualizações, das extensões arquiteturais mais ambiciosas, como orquestração distribuída e integração industrial. Para este artigo, a prioridade científica deverá ser resolver a degradação do desempenho após a adaptação e validar o respetivo custo computacional.

**P2 — Referência a normas e níveis de segurança**
A referência à IEC 61508 e ao nível SIL 2 deve ser utilizada com cautela, uma vez que o protótipo atual não apresenta uma avaliação de segurança funcional nem demonstra conformidade com esses requisitos. Sugiro apresentar esta integração apenas como uma possibilidade de investigação futura, distinguindo claramente a adoção de princípios de engenharia da demonstração formal de conformidade.


**P3 — Revisão e atualização das referências**
Recomendo rever o ficheiro `references.bib` para garantir que todas as referências apresentam autores, título, publicação, ano e DOI, sempre que disponíveis. Algumas entradas estão incompletas ou identificadas apenas pelo título. Sugiro também verificar a relevância das referências face às contribuições do artigo e privilegiar trabalhos diretamente relacionados com Edge AI, drift-aware learning e manutenção preditiva industrial.
