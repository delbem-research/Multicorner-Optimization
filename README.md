# TabelasCantos

Algoritmo evolutivo multiobjetivo (MOEA) projetado para mapear **primeiro os cantos da fronteira de Pareto** por meio de subpopulações adaptativas e **depois espalhar soluções** de forma uniforme pelo restante da fronteira.

Indicado especialmente para problemas com fronteiras **irregulares, invertidas, desconexas ou com múltiplos vértices**, onde métodos baseados em vetores de referência fixos desperdiçam avaliações em regiões vazias.

---

## 1. A Intuição

A maioria dos algoritmos multiobjetivo tenta cobrir a fronteira inteira de uma vez. Em problemas de geometria complexa, isso costuma arredondar ou perder as extremidades da fronteira. O **TabelasCantos** inverte essa lógica e divide a busca em duas etapas:

1. **Exploração dos cantos (Fase 1):** A partir de um eixo central estimado no espaço de objetivos, o algoritmo solta $K$ grupos exploradores (chamados de **tabelas**). Cada tabela tem seu próprio território angular e avança em direção ao ponto mais periférico que consegue encontrar. Quando uma tabela para de progredir por várias gerações, ela conclui que chegou a um canto real da fronteira, **finca uma bandeira permanente (âncora)** naquele ponto e é **liberada** para saltar para outra região vazia. As âncoras já fincadas passam a repelir as demais tabelas, forçando a descoberta de cantos novos.
2. **Preenchimento da fronteira (Fase 2):** Com os cantos mapeados e protegidos, o algoritmo abandona a busca focada apenas nas extremidades e passa a distribuir a população de tamanho $N$ ao longo de toda a fronteira, mantendo o maior espaçamento angular possível entre as soluções.

---

## 2. Visão Geral (Pseudocódigo)

O ciclo completo gerencia um orçamento total de $N \times (n_{\text{ger}} + 1)$ avaliações:

```text
INICIALIZAÇÃO
  Gera população inicial uniforme em [0, 1]^n_var e avalia (F, CV)
  Estima o eixo central inicial pela média dos objetivos normalizados
  Monta K + 1 tabelas de tamanho mu (Tabela 0 = eixo central; Tabelas 1..K = periféricas)

FASE 1 — BUSCA DE CANTOS (até frac_fase1 do orçamento)
  Enquanto houver orçamento da Fase 1:
    1. Gera mu filhos por tabela (torneio local + mistura aleatória entre tabelas)
    2. Avalia os filhos e une com os membros atuais, removendo duplicatas
    3. A cada intervalo_eixo do orçamento, recalcula o eixo central pelas extremidades
    4. Atualiza as direções das tabelas:
       - Tabelas presas escolhem o candidato mais periférico na própria célula angular
       - Tabelas livres saltam para a região periférica mais distante das âncoras
    5. Preenche cada tabela com os mu melhores pontos na sua direção (Tchebycheff)
    6. Testa estagnação de cada tabela periférica (janela de JANELA gerações):
       - Se nem o recorde de ângulo nem a nota melhoraram acima de TOLERANCIA:
           Fixa o melhor ponto como âncora permanente (passa a repelir outras buscas)
           Marca a tabela como livre para a próxima geração

TRANSIÇÃO
  Filtra as âncoras permanentes, mantendo apenas as não-dominadas

FASE 2 — ESPALHAMENTO (até o fim do orçamento)
  Enquanto houver orçamento restante:
    1. Gera nova população de filhos (combinando população principal e tabelas)
    2. Seleciona os N sobreviventes por frentes de Pareto (factíveis primeiro)
    3. Na frente crítica (que não cabe inteira), protege as âncoras e aplica
       truncamento angular por k-vizinhos mais próximos (k = 3)
```

---

## 3. Como os Mecanismos Funcionam

### 3.1. O que é um canto e como as tabelas navegam

Diferente de abordagens que buscam apenas os $M$ extremos alinhados aos eixos coordenados, aqui um **canto** é definido geometricamente como um ponto não-dominado cujo **ângulo em relação ao eixo central** é um máximo local.

- **Normalização robusta:** A cada passo, os objetivos são normalizados como $F_{\text{norm}} = (F - \text{ideal}) / \text{escala}$, onde o `ideal` é o mínimo entre os factíveis e a `escala` é medida apenas sobre a **primeira frente não-dominada** (evitando que pontos dominados distantes distorçam os ângulos).
- **Métrica angular:** Os vetores normalizados são projetados na esfera unitária ($u = v / \max(\Vert{}v\Vert{}, 10^{-12})$) e o ângulo entre dois vetores unitários é medido por $\theta(u, v) = \arccos(\text{clip}(u \cdot v, -1, 1))$.
- **Eixo central adaptativo:** Começa na direção do centroide inicial e é periodicamente reestimado (a cada `intervalo_eixo` do orçamento) como a média normalizada das extremidades conhecidas (melhor ponto de cada tabela periférica somado às âncoras permanentes).
- **Seleção dentro de cada tabela:** Cada tabela segue um vetor de direção unitário $w$ (com piso de $10^{-6}$ por componente) e classifica todos os candidatos pela **função de Tchebycheff aumentada** (menor é melhor):

$$g(F_{\text{norm}}, w) = \max_i \left( \frac{F_{\text{norm}, i}}{w_i} \right) + \rho \sum_i F_{\text{norm}, i}$$

O termo do máximo puxa a tabela exatamente na direção $w$; o termo $\rho$ desempata soluções colineares a favor das mais convergidas. Pontos infactíveis recebem penalidade $10^{12} + CV$.

### 3.2. Células angulares e repulsão

Para impedir que todas as tabelas corram para o mesmo canto, a escolha das novas direções periféricas separa as tabelas em dois estados:

- **Tabelas presas (com memória):** Cada candidato é atribuído à célula da direção anterior mais próxima dele em ângulo (direções anteriores coincidentes dentro de $10^{-6}\text{ rad}$ compartilham a mesma célula). A tabela só escolhe dentro da própria célula, maximizando a soma do ângulo ao eixo central com os ângulos às âncoras permanentes e às demais âncoras já escolhidas naquela geração.
- **Tabelas livres (recém-liberadas ou com célula vazia):** Podem escolher entre todos os candidatos. O escore soma o ângulo ao eixo central com o **menor ângulo** até qualquer âncora existente (permanente ou recém-escolhida), fazendo a tabela saltar para a ponta mais isolada da fronteira.

### 3.3. Detecção de estagnação e âncoras permanentes

Cada tabela periférica mantém um histórico deslizante de tamanho `JANELA` (padrão `40` gerações) com o seu maior ângulo já atingido e o seu melhor ponto pela nota de Tchebycheff.

Quando o histórico ultrapassa `JANELA` gerações, o estado atual é comparado com o de `JANELA` gerações atrás (com ambas as notas recalculadas sob a normalização e a direção atuais, garantindo comparação justa). Se **nem o recorde de ângulo subiu** nem **a nota melhorou** além da variação relativa `TOLERANCIA` (`1e-3`):

1. O melhor ponto do histórico é promovido a **âncora permanente**;
2. O histórico da tabela é zerado;
3. A tabela é marcada como **livre** para explorar outra região na geração seguinte.

### 3.4. Fase 2: Proteção de âncoras e truncamento angular

Na transição, âncoras permanentes que acabaram dominadas por soluções melhores são descartadas. A partir daí, a seleção ambiental de tamanho $N$ opera por frentes de dominância com proteção explícita:

- Frentes completas entram diretamente enquanto houver espaço.
- Na primeira frente que excede $N$, os indivíduos das frentes anteriores e as âncoras presentes nessa frente são **protegidos**.
- O excesso é eliminado pelo **truncamento angular por k-NN** (inspirado no SPEA2, mas usando distância angular em vez de euclidiana): a cada iteração, remove-se o ponto não protegido com o menor vetor ordenado $(d_1, d_2, d_3)$ de ângulos aos 3 vizinhos mais próximos.
- Caso o número de protegidos ultrapasse $N$, aciona-se uma seleção reserva gulosa que escolhe iterativamente o ponto com maior afastamento angular em relação aos já selecionados.

### 3.5. Componentes padrão adotados

- **Operadores genéticos:** Cruzamento SBX (`pc = 0.9`, `eta = 20`) e Mutação Polinomial (`pm = 1/n_var`, `eta = 20`) com limites em $[0, 1]$. Na Fase 1, os pais saem de torneios binários locais na tabela, mas cada par tem probabilidade `p_aleatorio` de ser substituído por pais sorteados de toda a população (evitando estagnação em ótimos locais).
- **Restrições:** Regra de viabilidade primeiro — qualquer solução factível ($CV \le 0$) domina qualquer infactível; infactíveis são ranqueados em ordem crescente de violação $CV$.

---

## 4. Instalação e Estrutura do Repositório

### Requisitos

- Python 3.10+
- `numpy` >= 1.24
- *(Opcional, para benchmarks, métricas e gráficos)* `moeabench`, `matplotlib`, `scipy`

```bash
git clone [https://github.com/](https://github.com/)[usuario]/[repositorio].git
cd [repositorio]
pip install -r requirements.txt
```

### Estrutura

```text
.
├── tabelas_cantos.py      # Implementação principal do algoritmo
├── experimentos/          # Scripts de benchmark, integração moeabench e análise estatística
├── resultados/            # Tabelas, logs e figuras geradas
├── requirements.txt
└── README.md
```

---

## 5. Uso Rápido

### Convenções de entrada e saída

- Variáveis de decisão `X` devem estar normalizadas no intervalo $[0, 1]$.
- Todos os objetivos `F` são **minimizados** (matriz com formato `(n_pontos, n_obj)`).
- A violação de restrição `CV` é um vetor de tamanho `n_pontos`, onde $CV \le 0$ indica solução factível (para problemas sem restrição, retorne um vetor de zeros).

### Exemplo em Python

```python
import numpy as np
from tabelas_cantos import executa

def avaliar_problema(X):
    # Exemplo simples (ZDT1 simplificado: 2 objetivos, sem restrições)
    f1 = X[:, 0]
    g = 1.0 + 9.0 * X[:, 1:].mean(axis=1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    F = np.column_stack([f1, f2])
    CV = np.zeros(len(X))
    return F, CV

X, F, CV, info = executa(
    avaliar=avaliar_problema,
    n_obj=2,
    n_var=10,
    N=100,
    n_ger=200,
    seed=42,
)
```

### Metadados retornados em `info`

A função `executa()` retorna `(X, F, CV, info)` da população final. O dicionário `info` expõe o diagnóstico interno da execução:

| Chave | Descrição |
| --- | --- |
| `[ancoras]` | Âncoras mantidas na população final. |
| `[permanentes]` | Âncoras permanentes fixadas ao longo da Fase 1. |
| `[fim_fase1]` | Número de avaliações consumidas ao encerrar a Fase 1. |
| `[descartadas]` | Quantidade de âncoras permanentes dominadas e removidas na transição. |
| `[avaliacoes]` | Total de avaliações efetivamente gastas. |
| `K` | Número de tabelas periféricas utilizado na execução. |

### Registro por geração com `callback`

O parâmetro `callback(X, F, CV)` é chamado ao final de cada geração, permitindo integrar o algoritmo a wrappers de avaliação (como `moeabench`) ou gravar a evolução da fronteira:

```python
historico_F = []

def registrar(X, F, CV):
    historico_F.append(F.copy())

X, F, CV, info = executa(
    avaliar=avaliar_problema,
    n_obj=2,
    n_var=10,
    N=100,
    n_ger=200,
    seed=42,
    callback=registrar,
)
```

---

## 6. Parâmetros e Guia de Ajuste

### Parâmetros de `executa()`

| Parâmetro | Padrão | Descrição |
| --- | --- | --- |
| `avaliar` | *(obrigatório)* | Função que recebe `X` em $[0, 1]$ e retorna `(F, CV)`. |
| `n_obj` | *(obrigatório)* | Número de objetivos do problema ($M$). |
| `n_var` | *(obrigatório)* | Número de variáveis de decisão. |
| `N` | *(obrigatório)* | Tamanho alvo da população. |
| `n_ger` | *(obrigatório)* | Número de gerações; define o orçamento total como $N \times (n_{\text{ger}} + 1)$. |
| `seed` | `0` | Semente para reprodutibilidade completa (controla tanto `default_rng` quanto `np.random`). |
| `K` | `2 * n_obj` | Número de tabelas periféricas na Fase 1 (total de $K + 1$ tabelas de tamanho $\mu = \max(2, \lfloor N / (K + 1) \rfloor)$). |
| `rho` | `0.1` | Peso da soma na função de Tchebycheff aumentada. |
| `p_aleatorio` | `0.1` | Probabilidade de um par de pais na Fase 1 vir da união de todas as tabelas. |
| `frac_fase1` | `0.7` | Fração do orçamento dedicada à Fase 1 (busca de cantos). |
| `frac_tabelas` | `0.1` | Fração dos filhos da Fase 2 gerada a partir das tabelas. |
| `intervalo_eixo` | `0.1` | Frequência (em fração do orçamento) com que o eixo central é recalculado. |
| `callback` | `None` | Função opcional chamada a cada geração com `(X, F, CV)`. |

### Constantes internas da Fase 1

| Constante | Valor | Papel |
| --- | --- | --- |
| `JANELA` | `40` | Número de gerações sem progresso necessárias para fixar uma âncora permanente. |
| `TOLERANCIA` | `1e-3` | Melhoria relativa mínima (em ângulo ou nota) para considerar que a tabela ainda está progredindo. |

### Diretrizes práticas de ajuste

- **Fronteiras com muitos vértices ou desconexas:** aumente `K` acima de `2 * n_obj` para explorar mais regiões periféricas em paralelo, lembrando que o tamanho de cada tabela ($\mu$) diminui à medida que `K` cresce.
- **Orçamentos curtos (poucas gerações):** reduza `frac_fase1` (ex.: `0.4`–`0.5`) ou `JANELA` para reservar avaliações suficientes ao espalhamento na Fase 2.
- **Problemas de geometria simples ou regular:** valores menores de `frac_fase1` evitam investir avaliações em excesso na busca de cantos triviais.

---

## 7. Complexidade Computacional e Limitações Conhecidas

### Complexidade

- **Ordenação por frentes de Pareto (`_frentes`):** $O(n^2 M)$ em tempo e memória por geração na Fase 2, onde $n$ é o tamanho da população combinada e $M$ o número de objetivos.
- **Truncamento angular por k-NN (`truncamento_knn_angular`):** $O(n_{\text{crit}}^2 \log n_{\text{crit}})$ no pior caso sobre a frente crítica, com atualização incremental restrita aos pontos afetados por cada remoção.
- **Fase 1:** custo por geração proporcional a $(K + 1) \cdot n_{\text{cand}} \cdot M$ para avaliação de notas e ângulos.

### Limitações conhecidas

- **Muitos objetivos (MaOPs):** conforme $M$ cresce, a fração de soluções não-dominadas na primeira frente aumenta rapidamente, elevando o custo do truncamento angular e exigindo mais tabelas `K` para cobrir todos os vértices.
- **Fronteiras regulares (simplexo padrão):** em problemas convexos ou lineares regulares sem cantos adicionais, métodos de decomposição com vetores de referência fixos (como MOEA/D e NSGA-III) podem alcançar cobertura semelhante com menor sobrecarga exploratória.
- **Sensibilidade à janela de estagnação:** valores muito baixos de `JANELA` podem fixar âncoras prematuramente antes da convergência real à fronteira; valores altos demais retardam a liberação das tabelas para novas regiões.

---

## 8. Reprodução dos Experimentos

Para executar a bateria comparativa de benchmarks (com múltiplas sementes fixas e métricas de qualidade como Hipervolume e IGD/IGD+):

```bash
python experimentos/[rodar_benchmarks.py]
```

> **Sugestão visual:** insira aqui uma figura gerada pelos scripts de experimento (ex.: `![Fases do TabelasCantos](resultados/fases_exemplo.png)`) destacando as âncoras descobertas ao fim da Fase 1 em contraste com a população espalhada ao fim da Fase 2 em uma fronteira irregular.

---

## 9. Referências e Contexto Acadêmico

### Referências dos componentes adotados

- **SBX:** Deb, K., & Agrawal, R. B. (1995). *Simulated Binary Crossover for Continuous Search Space*. Complex Systems, 9(2), 115–148.
- **Mutação Polinomial:** Deb, K., & Goyal, M. (1996). *A Combined Genetic Adaptive Search (GeneAS) for Engineering Design*. Computer Science and Informatics, 26, 30–45.
- **Escalarização de Tchebycheff Aumentada:** Steuer, R. E., & Choo, E. U. (1983). *An interactive weighted Tchebycheff procedure for multiple objective programming*. Mathematical Programming, 26, 326–344.
- **Tratamento de Restrições (Viabilidade Primeiro):** Deb, K. (2000). *An efficient constraint handling method for genetic algorithms*. Computer Methods in Applied Mechanics and Engineering, 186(2–4), 311–338.
- **Truncamento por k-NN (inspiração do SPEA2):** Zitzler, E., Laumanns, M., & Thiele, L. (2001). *SPEA2: Improving the Strength Pareto Evolutionary Algorithm*. TIK-Report 103, ETH Zurich.

### Contexto

Projeto desenvolvido no âmbito de Iniciação Científica em **ICMC**, por **Luis Eduardo Aires Coimbra**, sob orientação de **Alexandre Botazzo Cláudio Delbem**.

### Licença

Distribuído sob a licença **[MIT]**. Consulte o arquivo `LICENSE` para mais detalhes.