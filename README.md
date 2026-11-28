# TabelasCantos

Algoritmo evolutivo multiobjetivo (MOEA) que **primeiro mapeia os cantos da fronteira de Pareto** com subpopulações adaptativas (as *tabelas*) e **depois espalha** a população pelo restante da fronteira.

É indicado para fronteiras **irregulares, invertidas, desconexas ou com vários vértices**, onde vetores de referência fixos desperdiçam avaliações em regiões vazias.

Arquivo único: `tabelas_cantos.py` (depende só de `numpy`). Ponto de entrada: `executa(...)`.

---

## Sumário

1. [Intuição](#1-intuição)
2. [Vocabulário](#2-vocabulário)
3. [Fórmulas](#3-fórmulas)
4. [Passo a passo e onde está no código](#4-passo-a-passo-e-onde-está-no-código)
5. [Uso rápido](#5-uso-rápido)
6. [Parâmetros e constantes](#6-parâmetros-e-constantes)
7. [Complexidade e limitações](#7-complexidade-e-limitações)
8. [Mapa do código](#8-mapa-do-código)
9. [Referências](#9-referências)

---

## 1. Intuição

A maioria dos MOEAs tenta cobrir a fronteira inteira de uma vez, e em geometrias complexas isso arredonda ou perde as extremidades. O TabelasCantos separa o trabalho em duas fases:

1. **Fase 1 (busca de cantos).** Um **eixo central** é estimado no espaço de objetivos. $K$ tabelas periféricas, cada uma com seu território angular, avançam para o ponto mais afastado do eixo que conseguem achar. Quando uma tabela para de progredir por `JANELA` gerações, o algoritmo conclui que ela chegou a um canto, **fixa o ponto como âncora permanente** e **libera** a tabela para saltar a outra região. As âncoras permanentes repelem as demais, forçando a descoberta de cantos novos.
2. **Fase 2 (distribuição).** Com os cantos protegidos, o algoritmo espalha a população de tamanho $N$ pela fronteira, mantendo o maior espaçamento angular possível.

**O que é um canto aqui.** Um ponto não-dominado cujo ângulo ao eixo central é **máximo local**. Não é o mesmo que os $M$ extremos alinhados aos eixos: nos benchmarks simétricos as duas definições coincidem, em fronteiras assimétricas (como o DTLZ8) não.

---

## 2. Vocabulário

| Termo | Significado |
| --- | --- |
| **Eixo central** $e$ | Vetor unitário no espaço de objetivos normalizado, em torno do qual se medem os ângulos. Começa no centroide e é reestimado durante a fase 1. |
| **Tabela** | Subpopulação de $\mu$ pontos, ordenada pela nota numa direção $w$. A tabela 0 segue o eixo central; as tabelas $1..K$ são as **periféricas**. |
| **Direção** $w_k$ | Vetor unitário que a tabela $k$ persegue. |
| **Âncora** | Melhor ponto de uma tabela periférica (primeiro membro). Muda a cada geração. |
| **Âncora permanente** | Ponto fixado quando uma tabela converge. Tem direção fixa $w$, repele as outras e é protegida na fase 2. |
| **Célula angular** | Região de uma tabela *presa*: os candidatos cuja direção anterior mais próxima é a dela. |
| **Presa / livre** | Tabela *presa* segue seu território. Tabela *livre* acabou de fixar uma âncora e pode escolher em qualquer lugar. |
| **Repulsoras** | Direções das âncoras permanentes, usadas na escolha das novas âncoras. |

---

## 3. Fórmulas

Notação: $F$ são os objetivos (minimizados), $\tilde F$ os normalizados, $M$ o número de objetivos, $\Vert\cdot\Vert$ a norma euclidiana.

### 3.1 Normalização

$$\tilde F = \frac{F - z^{\text{ideal}}}{s}, \qquad z^{\text{ideal}}_i = \min_{x\ \text{factível}} F_i(x), \qquad s_i = \max\big(\max_{x\in \mathcal F_1} F_i(x) - z^{\text{ideal}}_i,\ 10^{-12}\big)$$

$\mathcal F_1$ é a primeira frente não-dominada entre os factíveis. Medir a escala só nela impede que um ponto dominado e distante estique os eixos e distorça os ângulos. Sem factíveis, o ideal usa todos os pontos.

*Código:* `ponto_ideal`, `primeira_frente`, `referencia`.

### 3.2 Ângulos

Projeção na esfera unitária e ângulo entre dois vetores unitários:

$$u = \frac{v}{\max(\Vert v\Vert,\ 10^{-12})}, \qquad \theta(u, v) = \arccos\big(\text{clip}(u\cdot v,\ -1,\ 1)\big)$$

Ângulo de um ponto $j$ ao eixo central:

$$\theta_j = \arccos\!\left(\frac{\tilde F_j}{\Vert\tilde F_j\Vert}\cdot e\right)$$

*Código:* `unitarios`, `angulos`.

**Por que ângulo e não distância?** O ângulo mede a *direção* do ponto a partir do ideal, independentemente de quão convergido ele está. Um canto é um ponto de direção extrema, e dois pontos na mesma direção são redundantes mesmo a distâncias diferentes.

### 3.3 Eixo central

**Inicial** (centroide de todos os pontos normalizados da população inicial):

$$c = \max\!\Big(\tfrac{1}{n}\sum_j \tilde F_j,\ 10^{-6}\Big), \qquad e = \frac{c}{\Vert c\Vert}$$

**Reestimado** a cada `intervalo_eixo` do orçamento, a partir das extremidades $E$ (melhor ponto de cada tabela periférica mais as âncoras permanentes):

$$c = \max\!\Big(\tfrac{1}{|E|}\sum_{j\in E} \tilde F_j,\ 10^{-6}\Big), \qquad e = \frac{c}{\Vert c\Vert}$$

O piso de $10^{-6}$ evita componente nula ou negativa (o eixo vira divisor na nota).

*Código:* `_Execucao.inicializa`, `eixo_pelas_extremidades`, `_Execucao.atualiza_eixo`.

### 3.4 Nota de Tchebycheff aumentada

Nota de $\tilde F$ na direção $w$ (**menor é melhor**), com piso de $10^{-6}$ em cada componente de $w$:

$$g(\tilde F, w) = \max_i \frac{\tilde F_i}{w_i} + \rho \sum_i \tilde F_i, \qquad \text{infactível: } g = 10^{12} + CV$$

O máximo põe o mínimo onde a direção $w$ encontra a fronteira. O termo em $\rho$ desempata pontos na mesma direção a favor do mais convergido. A penalidade faz qualquer factível vencer qualquer infactível, e entre infactíveis vence o de menor violação.

*Código:* `nota`, `nota_do_ponto`.

### 3.5 Direções e células

Direção da tabela periférica $k$ = vetor unitário da sua âncora $a_k$, com piso de $10^{-6}$; a tabela 0 usa $w_0 = e$:

$$w_k = \max\!\Big(\frac{\tilde F_{a_k}}{\Vert\tilde F_{a_k}\Vert},\ 10^{-6}\Big)$$

Célula de cada candidato $j$ entre as $K$ direções anteriores $w^{\text{ant}}_k$:

$$\text{célula}(j) = \arg\min_k\ \theta(u_j,\, w^{\text{ant}}_k)$$

Direções anteriores com $\theta < 10^{-6}$ rad entre si formam uma só célula.

### 3.6 Escolha das âncoras (repulsão)

Para cada candidato $j$, com $R$ o conjunto das âncoras permanentes e das já escolhidas na mesma chamada:

| Tabela | Onde escolhe | Escore (maior vence) |
| --- | --- | --- |
| **Presa** | Só na sua célula | $\displaystyle \theta_j + \sum_{r\in R}\theta(u_j, r)$  (**soma**) |
| **Livre** (ou de célula vazia) | Em todos os candidatos | $\displaystyle \theta_j + \min_{r\in R}\theta(u_j, r)$  (**menor**; vale 0 se $R=\emptyset$) |

A **soma** mantém a tabela na sua região, com leve repulsão de todas as âncoras. O **menor** faz a tabela liberada saltar para a ponta mais isolada, longe da âncora mais próxima. A ordem das escolhas importa: cada âncora escolhida entra em $R$ e empurra as seguintes.

*Código:* `escolhe_ancoras_com_memoria`.

### 3.7 Critério de convergência (por tabela periférica)

Cada tabela guarda uma janela de `JANELA` pares $(\text{recordista}, \text{recorde})$:

- **recorde** = maior ângulo ao eixo já alcançado (máximo acumulado);
- **recordista** = ponto de menor nota na direção atual da tabela.

Com mais de `JANELA` entradas, compara-se o estado atual com o de `JANELA` gerações atrás, com TOL = `TOLERANCIA` ($10^{-3}$):

$$\text{subiu} \iff \text{recorde}_{\text{atual}} - \text{recorde}_{\text{antigo}} > \text{TOL}\cdot|\text{recorde}_{\text{antigo}}|$$

$$\text{melhorou} \iff g_{\text{antigo}} - g_{\text{atual}} > \text{TOL}\cdot|g_{\text{antigo}}|$$

Se **nem subiu nem melhorou**, o recordista vira âncora permanente e a tabela é liberada. As duas notas $g$ são recalculadas com a normalização e a direção *atuais*, porque a escala muda a cada geração.

*Código:* `_Execucao.passo4_testa_convergencia`.

### 3.8 Truncamento angular por k-NN (fase 2)

Na frente que não cabe inteira, remove-se repetidamente o ponto **não protegido** com o menor vetor lexicográfico dos ângulos aos $k=3$ vizinhos mais próximos:

$$\text{remove } j^\star = \operatorname{lexmin}_j\ \big(d_1(j),\ d_2(j),\ d_3(j)\big), \qquad d_m(j) = m\text{-ésimo menor } \theta(u_j, u_i),\ i\neq j$$

Inspirado no SPEA2, trocando distância euclidiana por ângulo. Depois de cada remoção, só os pontos que tinham o removido entre seus $k$ vizinhos têm a lista recalculada.

*Código:* `truncamento_knn_angular` (e `truncamento_knn_angular_simples` para $n \le k$).

---

## 4. Passo a passo e onde está no código

`executa()` cria um objeto `_Execucao` e chama as etapas em ordem:

```python
busca = _Execucao(...)
busca.inicializa()   # população inicial, eixo, primeiras tabelas
busca.fase1()        # busca de cantos
busca.transicao()    # filtra as âncoras permanentes
busca.fase2()        # distribuição
return busca.resultado()
```

**Orçamento:** $N\cdot(n_{\text{ger}}+1)$ avaliações. Toda avaliação passa por `_Execucao.avalia`, que conta o gasto.

### Inicialização — `_Execucao.inicializa`

1. Sorteia $(K+1)\cdot\mu$ pontos uniformes em $[0,1]^{n_{\text{var}}}$ e avalia, com $\mu=\max(2,\lfloor N/(K+1)\rfloor)$. A população da fase 1 pode ficar um pouco abaixo de $N$.
2. Calcula o eixo inicial pelo centroide (§3.3) e agenda a próxima reestimativa.
3. Monta as primeiras tabelas com `monta_tabelas`: sem memória, todas as âncoras saem da escolha gulosa.
4. Inicia o `historico[k]` de cada tabela periférica com `(melhor ponto, ângulo)`.

### Fase 1 — `_Execucao.fase1`

Enquanto a próxima geração couber em `frac_fase1` do orçamento (cada geração custa $(K+1)\mu$ avaliações):

| Passo | O que acontece | Código |
| --- | --- | --- |
| **1** | Cada tabela gera $\mu$ filhos: pais por torneio binário pela nota $g$ dentro da tabela; cada par é trocado, com probabilidade `p_aleatorio`, por dois indivíduos sorteados de *todas* as tabelas; SBX + mutação polinomial. Avalia os filhos e une com os membros atuais, sem duplicatas. | `passo1_filhos_das_tabelas`, `gera_filhos`, `uniao` |
| **2** | Se for a hora (`intervalo_eixo`), reestima o eixo (§3.3). Normaliza os candidatos (§3.1). Escolhe as $K$ novas âncoras (§3.6): presas na própria célula, livres em qualquer lugar. | `passo2_e_3_novas_tabelas`, `atualiza_eixo`, `escolhe_ancoras_com_memoria` |
| **3** | Define as direções $w_0=e$ e $w_k$ (§3.5) e enche cada tabela com os $\mu$ pontos de menor nota $g$ na sua direção. Nenhuma tabela está mais livre. | `monta_tabelas`, `nota` |
| **4** | Atualiza o histórico de cada tabela periférica e testa a convergência (§3.7). Se convergiu: fixa a âncora permanente, guarda a direção dela, zera o histórico e marca a tabela como livre. | `passo4_testa_convergencia`, `situacao_das_tabelas` |

Um mesmo ponto pode estar em várias tabelas, pois cada uma compara todos os candidatos.

### Transição — `_Execucao.transicao`

Só passam as âncoras permanentes **não-dominadas** pelas tabelas e pelas outras âncoras (uma âncora fixada cedo pode ser superada depois). A população principal $P$ da fase 2 começa como as tabelas mais as âncoras que sobraram. O número descartado vai em `info["permanentes_descartadas"]`.

### Fase 2 — `_Execucao.fase2`

Enquanto couberem $N$ avaliações, cada geração faz:

| Etapa | O que acontece | Código |
| --- | --- | --- |
| **Filhos** | `round(frac_tabelas·N)` filhos vêm das tabelas (sorteados dos que elas produzem; só esses são avaliados). O resto vem de pares sorteados de $P$, **sem torneio**. | `fase2_filhos` |
| **Tabelas** | Continuam se movendo (passos 2 e 3), sem liberação e sem novas âncoras. | `fase2_atualiza_tabelas` |
| **Permanentes** | Cada âncora permanente só é trocada por um ponto de nota **estritamente menor** na sua direção fixa. Quem a domina sempre tem nota menor. | `fase2_atualiza_permanentes` |
| **Sobreviventes** | Seleciona $N$ entre $P\cup Q$ (filhos), o melhor de cada tabela periférica e as permanentes. Os dois últimos grupos são **protegidos**. | `fase2_seleciona_sobreviventes`, `selecao_por_frentes` |

**Seleção por frentes (`selecao_por_frentes`):**

1. Ordena por frentes de dominância, factíveis primeiro, infactíveis por $CV$ (`frentes_com_restricao`).
2. Frentes inteiras entram enquanto cabem.
3. Na primeira que não cabe, os já escolhidos e as âncoras dessa frente são protegidos; o excesso sai pelo truncamento k-NN angular (§3.8). Os protegidos de frentes anteriores contam como vizinhos.
4. Se os protegidos não couberem nas vagas, `selecao_por_angulo` escolhe gulosamente o ponto de maior afastamento angular dos já escolhidos.

### Saída — `_Execucao.resultado`

Devolve `(X, F, CV, info)` da população $P$ final.

---

## 5. Uso rápido

### Convenções

- `X` em $[0,1]$, forma `(n_pontos, n_var)`.
- `F` minimizado, forma `(n_pontos, n_obj)`.
- `CV` vetor de tamanho `n_pontos`; $CV\le0$ é factível (sem restrições, devolva zeros).

### Exemplo

```python
import numpy as np
from tabelas_cantos import executa

def avaliar_problema(X):
    # ZDT1: 2 objetivos, sem restrições
    f1 = X[:, 0]
    g = 1.0 + 9.0 * X[:, 1:].mean(axis=1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2]), np.zeros(len(X))

X, F, CV, info = executa(avaliar=avaliar_problema, n_obj=2, n_var=10, N=100, n_ger=200, seed=42)
```

### Chaves de `info`

| Chave | Descrição |
| --- | --- |
| `ancoras_X`, `ancoras_F` | Melhor ponto de cada tabela periférica ao fim (uma linha por tabela, $K$ linhas). |
| `permanentes_X`, `permanentes_F` | Âncoras permanentes que sobreviveram à transição e à fase 2. |
| `permanentes_descartadas` | Quantas permanentes foram descartadas na transição por estarem dominadas. |
| `fim_fase1` | Avaliações gastas ao fim da fase 1. |
| `avaliacoes` | Total de avaliações gastas. |
| `K` | Número de tabelas periféricas usado. |

### `callback`

`callback(X, F, CV)` é chamado ao fim de cada geração (na fase 1, com a união das tabelas; na fase 2, com $P$):

```python
historico_F = []
executa(avaliar=avaliar_problema, n_obj=2, n_var=10, N=100, n_ger=200, seed=42,
        callback=lambda X, F, CV: historico_F.append(F.copy()))
```

### Reprodutibilidade

`seed` inicializa o `default_rng` do algoritmo e também o `np.random` global usado pelos operadores genéticos. Mesma semente, mesma execução. Efeito colateral: `executa` reinicia o `np.random` global.

---

## 6. Parâmetros e constantes

| Parâmetro | Padrão | Descrição |
| --- | --- | --- |
| `avaliar` | *(obrigatório)* | `X` em $[0,1]$ → `(F, CV)`. |
| `n_obj`, `n_var` | *(obrigatórios)* | Número de objetivos e de variáveis. |
| `N` | *(obrigatório)* | Tamanho alvo da população. |
| `n_ger` | *(obrigatório)* | Gerações; orçamento $N(n_{\text{ger}}+1)$. |
| `seed` | `0` | Semente. |
| `K` | `2·n_obj` | Tabelas periféricas ($K+1$ tabelas de $\mu=\max(2,\lfloor N/(K+1)\rfloor)$ pontos). |
| `rho` | `0.1` | Peso da soma na nota de Tchebycheff. |
| `p_aleatorio` | `0.1` | Probabilidade de um par de pais da fase 1 vir de todas as tabelas. |
| `frac_fase1` | `0.7` | Fração do orçamento da fase 1. |
| `frac_tabelas` | `0.1` | Fração dos filhos da fase 2 gerada pelas tabelas. |
| `intervalo_eixo` | `0.1` | Período, em fração do orçamento, da reestimativa do eixo. |
| `callback` | `None` | Chamado a cada geração com `(X, F, CV)`. |

| Constante | Valor | Papel |
| --- | --- | --- |
| `JANELA` | `40` | Gerações de histórico comparadas no teste de convergência. |
| `TOLERANCIA` | `1e-3` | Melhoria relativa mínima, em ângulo ou nota, para a tabela contar como progredindo. |

**Operadores:** SBX ($p_c=0.9$, $\eta=20$) e mutação polinomial ($p_m=1/n_{\text{var}}$, $\eta=20$), limites $[0,1]$. O SBX devolve dois filhos e só o primeiro é usado.

**Ajuste prático**

- Fronteira com muitos vértices ou desconexa: aumente `K` (cada tabela fica menor).
- Orçamento curto: reduza `frac_fase1` ou `JANELA`.
- Geometria simples e regular: `frac_fase1` menor evita gastar avaliações em cantos triviais.

---

## 7. Complexidade e limitações

**Complexidade**

- Frentes de Pareto (`_frentes`): $O(n^2 M)$ por geração na fase 2, com $n$ o tamanho da população combinada.
- Fase 1: custo por geração proporcional a $(K+1)\cdot n_{\text{cand}}\cdot M$ para notas e ângulos.
- Truncamento k-NN angular: dominado pela matriz de ângulos, $O(n_{\text{crit}}^2 M)$, mais a ordenação dos vizinhos.

**Limitações**

- **Muitos objetivos:** a fração de não-dominados cresce, encarecendo frentes e truncamento, e são necessárias mais tabelas.
- **Fronteiras regulares (simplexo):** métodos com vetores de referência fixos (MOEA/D, NSGA-III) tendem a ter cobertura semelhante com menos sobrecarga.
- **Sensibilidade ao critério de convergência:** `JANELA` pequena pode fixar âncoras antes de convergirem; grande demais atrasa a liberação das tabelas. A transição descarta as que acabam dominadas.
- Pode terminar mais longe da fronteira que métodos que só buscam convergência, pois parte do orçamento vai para os cantos.

---

## 8. Mapa do código

| Bloco | Funções |
| --- | --- |
| Operadores | `sbx_crossover`, `polynomial_mutation` |
| Dominância | `_frentes`, `frentes_com_restricao` |
| Geometria | `unitarios`, `angulos`, `ponto_ideal`, `primeira_frente`, `referencia`, `nota` |
| Fase 1: tabelas | `escolhe_ancoras_com_memoria`, `monta_tabelas`, `gera_filhos`, `uniao` |
| Fase 1: convergência | `situacao_das_tabelas`, `nota_do_ponto`, `eixo_pelas_extremidades` |
| Fase 2: seleção | `selecao_por_frentes`, `truncamento_knn_angular`, `truncamento_knn_angular_simples`, `selecao_por_angulo` |
| Orquestração | `_Execucao` (`inicializa`, `fase1`, `transicao`, `fase2`, `resultado`), `executa` |

---

## 9. Referências

- **SBX:** Deb & Agrawal (1995). *Simulated Binary Crossover for Continuous Search Space.* Complex Systems, 9(2), 115–148.
- **Mutação polinomial:** Deb & Goyal (1996). *A Combined Genetic Adaptive Search (GeneAS) for Engineering Design.* Computer Science and Informatics, 26, 30–45.
- **Tchebycheff aumentada:** Steuer & Choo (1983). *An interactive weighted Tchebycheff procedure for multiple objective programming.* Mathematical Programming, 26, 326–344.
- **Viabilidade primeiro:** Deb (2000). *An efficient constraint handling method for genetic algorithms.* Comput. Methods Appl. Mech. Eng., 186(2–4), 311–338.
- **Truncamento k-NN:** Zitzler, Laumanns & Thiele (2001). *SPEA2: Improving the Strength Pareto Evolutionary Algorithm.* TIK-Report 103, ETH Zurich.

Projeto de Iniciação Científica no ICMC/USP, por Luis Eduardo Aires Coimbra, sob orientação de Alexandre Botazzo Cláudio Delbem.