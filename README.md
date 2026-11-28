# TabelasCantos

Algoritmo evolutivo multiobjetivo (MOEA) que **primeiro mapeia os cantos da fronteira de Pareto** com subpopulações adaptativas, chamadas *tabelas*, e **depois espalha** a população pelo restante da fronteira.

É indicado para fronteiras **irregulares, invertidas, desconexas ou com vários vértices**, onde vetores de referência fixos desperdiçam avaliações em regiões vazias.

- Arquivo único: `tabelas_cantos.py`
- Dependência: `numpy`
- Ponto de entrada: `executa(...)`

---

## Sumário

1. Intuição
2. Vocabulário
3. Fórmulas
4. Passo a passo e onde está no código
5. Uso rápido
6. Parâmetros e constantes
7. Complexidade e limitações
8. Mapa do código
9. Referências

---

## 1. Intuição

A maioria dos MOEAs tenta cobrir a fronteira inteira de uma vez. Em geometrias complexas, isso arredonda ou perde as extremidades. O TabelasCantos divide o trabalho em duas fases.

**Fase 1: busca de cantos.** Um *eixo central* é estimado no espaço de objetivos. Há $K$ tabelas periféricas, cada uma com seu território angular, e cada uma avança para o ponto mais afastado do eixo que consegue achar. Quando uma tabela para de progredir por `JANELA` gerações, o algoritmo conclui que ela chegou a um canto. O ponto é fixado como *âncora permanente* e a tabela é *liberada* para saltar a outra região. As âncoras permanentes repelem as outras tabelas, o que força a descoberta de cantos novos.

**Fase 2: distribuição.** Com os cantos protegidos, o algoritmo espalha a população de tamanho $N$ pela fronteira, mantendo o maior espaçamento angular possível entre os pontos.

**O que é um canto aqui.** É um ponto não-dominado cujo ângulo ao eixo central é um *máximo local*. Não é o mesmo que os $M$ extremos alinhados aos eixos coordenados. Nos benchmarks simétricos as duas definições coincidem; em fronteiras assimétricas, como a do DTLZ8, não.

---

## 2. Vocabulário

| Termo | Significado |
| --- | --- |
| Eixo central | Vetor unitário $e$ no espaço de objetivos normalizado. Os ângulos são medidos em relação a ele. Começa no centroide e é reestimado durante a busca. |
| Tabela | Subpopulação de $\mu$ pontos, ordenada pela nota numa direção $w$. A tabela 0 segue o eixo central. As tabelas 1 a $K$ são as *periféricas*. |
| Direção | Vetor unitário $w_k$ que a tabela $k$ persegue. |
| Âncora | Melhor ponto (primeiro membro) de uma tabela periférica. Muda a cada geração. |
| Âncora permanente | Ponto fixado quando uma tabela converge. Tem direção fixa, repele as outras tabelas e é protegido na fase 2. |
| Célula angular | Território de uma tabela presa: os candidatos cuja direção anterior mais próxima é a dela. |
| Tabela presa | Tabela que escolhe sua nova âncora só dentro da própria célula. |
| Tabela livre | Tabela que acabou de fixar uma âncora permanente e pode escolher a nova âncora em qualquer lugar. |
| Repulsoras | Direções das âncoras permanentes, usadas na escolha das novas âncoras. |

---

## 3. Fórmulas

Notação:

- $F$: objetivos, todos minimizados;
- $\tilde{F}$: objetivos normalizados;
- $M$: número de objetivos;
- $\lVert v \rVert$: norma euclidiana de $v$.

### 3.1 Normalização

```math
\tilde{F} = \frac{F - z}{s}
```

```math
z_i = \min_{x \text{ factível}} F_i(x)
\qquad\qquad
s_i = \max\left( \max_{x \in F_1} F_i(x) - z_i ,\; 10^{-12} \right)
```

- $z$ é o ponto ideal: o menor valor de cada objetivo entre os pontos factíveis. Sem pontos factíveis, usa todos.
- $F_1$ é a primeira frente não-dominada entre os factíveis.
- Medir a escala só na primeira frente impede que um ponto dominado e distante estique os eixos e distorça os ângulos.

Código: `ponto_ideal`, `primeira_frente`, `referencia`.

### 3.2 Ângulos

Cada vetor é projetado na esfera unitária, e o ângulo entre dois vetores unitários é o arco-cosseno do produto escalar:

```math
u = \frac{v}{\max\left(\lVert v \rVert,\; 10^{-12}\right)}
\qquad\qquad
\theta(u, v) = \arccos\left( \mathrm{clip}(u \cdot v,\; -1,\; 1) \right)
```

Ângulo de um ponto $j$ ao eixo central:

```math
\theta_j = \arccos\left( \frac{\tilde{F}_j}{\lVert \tilde{F}_j \rVert} \cdot e \right)
```

O `clip` evita erro numérico quando o produto escalar passa um pouco de 1 por arredondamento.

**Por que ângulo e não distância?** O ângulo mede a *direção* do ponto a partir do ideal, sem depender de quão convergido ele está. Um canto é um ponto de direção extrema, e dois pontos na mesma direção são redundantes mesmo que estejam a distâncias diferentes do ideal.

Código: `unitarios`, `angulos`.

### 3.3 Eixo central

Eixo inicial, pelo centroide de todos os pontos normalizados da população inicial ($n$ pontos):

```math
c = \max\left( \frac{1}{n} \sum_{j=1}^{n} \tilde{F}_j ,\; 10^{-6} \right)
\qquad\qquad
e = \frac{c}{\lVert c \rVert}
```

Eixo reestimado a cada `intervalo_eixo` do orçamento, pela média das extremidades $E$ (o melhor ponto de cada tabela periférica mais as âncoras permanentes):

```math
c = \max\left( \frac{1}{|E|} \sum_{j \in E} \tilde{F}_j ,\; 10^{-6} \right)
\qquad\qquad
e = \frac{c}{\lVert c \rVert}
```

O máximo é tomado componente a componente. O piso de $10^{-6}$ evita componentes nulas ou negativas, porque o eixo também é usado como direção da tabela 0, e a nota divide por ela.

Código: `_Execucao.inicializa`, `eixo_pelas_extremidades`, `_Execucao.atualiza_eixo`.

### 3.4 Nota de Tchebycheff aumentada

Nota de um ponto na direção $w$. **Menor é melhor.**

```math
g(\tilde{F}, w) = \max_{i} \frac{\tilde{F}_i}{w_i} + \rho \sum_{i=1}^{M} \tilde{F}_i
```

Para um ponto infactível, a nota é $10^{12} + CV$.

- O termo do máximo põe o mínimo da nota onde a direção $w$ encontra a fronteira.
- O termo em $\rho$ desempata pontos sobre a mesma direção a favor do mais convergido.
- A penalidade faz qualquer ponto factível vencer qualquer infactível. Entre infactíveis, vence o de menor violação.

Código: `nota`, `nota_do_ponto`.

### 3.5 Direções e células

A tabela 0 usa $w_0 = e$. A tabela periférica $k$ usa o vetor unitário da sua âncora $a_k$, com piso de $10^{-6}$ em cada componente:

```math
w_k = \max\left( \frac{\tilde{F}_{a_k}}{\lVert \tilde{F}_{a_k} \rVert} ,\; 10^{-6} \right)
```

A célula de cada candidato $j$ é a direção anterior mais próxima dele em ângulo:

```math
\mathrm{celula}(j) = \arg\min_{k} \; \theta\left(u_j,\; w_k^{\mathrm{ant}}\right)
```

Direções anteriores que distam menos de $10^{-6}$ rad entre si formam uma só célula.

### 3.6 Escolha das âncoras (repulsão)

Seja $R$ o conjunto formado pelas direções das âncoras permanentes e pelas âncoras já escolhidas na mesma geração. O escore de cada candidato $j$ depende do estado da tabela. **Maior escore vence.**

Tabela presa, que escolhe só dentro da própria célula (escore **soma**):

```math
\mathrm{soma}(j) = \theta_j + \sum_{r \in R} \theta(u_j, r)
```

Tabela livre, ou presa com a célula vazia, que escolhe entre todos os candidatos (escore **menor**):

```math
\mathrm{menor}(j) = \theta_j + \min_{r \in R} \theta(u_j, r)
```

O segundo termo de $\mathrm{menor}$ vale 0 enquanto $R$ estiver vazio.

- A **soma** mantém a tabela no seu território, com uma repulsão leve de todas as âncoras.
- O **menor** faz a tabela liberada saltar para a ponta mais isolada, longe da âncora mais próxima.
- A ordem das escolhas importa: cada âncora escolhida entra em $R$ e empurra as seguintes.

Código: `escolhe_ancoras_com_memoria`.

### 3.7 Critério de convergência

Cada tabela periférica guarda uma janela com os últimos `JANELA` pares (recordista, recorde):

- **recorde**: o maior ângulo ao eixo já alcançado pela tabela (máximo acumulado);
- **recordista**: o melhor ponto da tabela pela nota na direção atual.

Quando há mais de `JANELA` entradas, o estado atual é comparado com o de `JANELA` gerações atrás. Com $\tau$ = `TOLERANCIA`:

```math
\text{o ângulo subiu} \iff \mathrm{recorde}_{\mathrm{atual}} - \mathrm{recorde}_{\mathrm{antigo}} > \tau \, \lvert \mathrm{recorde}_{\mathrm{antigo}} \rvert
```

```math
\text{a nota melhorou} \iff g_{\mathrm{antigo}} - g_{\mathrm{atual}} > \tau \, \lvert g_{\mathrm{antigo}} \rvert
```

Se **nem o ângulo subiu nem a nota melhorou**, o recordista vira âncora permanente e a tabela é liberada. As duas notas são recalculadas com a normalização e a direção *atuais*, porque a escala muda a cada geração e só assim a comparação é justa.

Código: `_Execucao.passo4_testa_convergencia`.

### 3.8 Truncamento angular por k vizinhos (fase 2)

Para cada ponto $j$, sejam $d_1(j) \le d_2(j) \le d_3(j)$ os ângulos aos seus 3 vizinhos mais próximos. Remove-se, um por vez, o ponto **não protegido** com o menor vetor $(d_1, d_2, d_3)$ em ordem lexicográfica: decide $d_1$, e $d_2$ e $d_3$ desempatam.

```math
j^{*} = \arg\min_{j \text{ não protegido}}^{\mathrm{lex}} \; \left( d_1(j),\; d_2(j),\; d_3(j) \right)
```

É o truncamento do SPEA2 com ângulo no lugar da distância euclidiana. Depois de cada remoção, só os pontos que tinham o removido entre os seus 3 vizinhos têm a lista recalculada.

Código: `truncamento_knn_angular`. Quando há no máximo 3 vagas, `truncamento_knn_angular_simples` aplica o mesmo critério recalculando tudo a cada remoção.

---

## 4. Passo a passo e onde está no código

### 4.1 Visão geral

`executa()` cria um objeto `_Execucao`, que guarda o estado da busca, e chama as etapas em ordem:

```python
busca = _Execucao(...)
busca.inicializa()        # população inicial, eixo e primeiras tabelas
busca.fase1()             # busca de cantos
busca.transicao()         # descarta as âncoras permanentes dominadas
busca.fase2()             # distribuição pela fronteira
return busca.resultado()  # (X, F, CV, info)
```

O mesmo fluxo, com as funções chamadas em cada geração:

```text
inicializa
  avalia a população inicial
  eixo = direção do centroide                         (3.3)
  monta_tabelas                                       (3.5, 3.4)

fase1: enquanto a próxima geração couber em frac_fase1 do orçamento
  passo 1  gera_filhos -> avalia -> uniao             (3.4)
  passo 2  atualiza_eixo                              (3.3)
           escolhe_ancoras_com_memoria                (3.6)
  passo 3  monta_tabelas                              (3.5, 3.4)
  passo 4  passo4_testa_convergencia                  (3.7)

transicao
  primeira_frente sobre permanentes + tabelas

fase2: enquanto couberem N avaliações
  etapa 1  fase2_filhos
  etapa 2  fase2_atualiza_tabelas                     (passos 2 e 3)
  etapa 3  fase2_atualiza_permanentes                 (3.4)
  etapa 4  fase2_seleciona_sobreviventes
           selecao_por_frentes -> truncamento_knn_angular   (3.8)
```

**Orçamento:** $N \cdot (n_{ger} + 1)$ avaliações. Toda avaliação passa por `_Execucao.avalia`, que conta o gasto.

**Tamanho das tabelas:** $\mu = \max(2, \lfloor N / (K+1) \rfloor)$. Uma geração da fase 1 custa $(K+1) \cdot \mu$ avaliações, que pode ser um pouco menos que $N$.

### 4.2 Inicialização

Método: `_Execucao.inicializa`.

1. **População inicial.** Sorteia $(K+1) \cdot \mu$ pontos uniformes em $[0,1]^{n_{var}}$ e os avalia.
2. **Eixo inicial.** Normaliza os objetivos (3.1) e toma a direção do centroide (3.3). Agenda a primeira reestimativa do eixo para `intervalo_eixo` do orçamento.
3. **Primeiras tabelas.** Chama `monta_tabelas` sem memória: ainda não há direções anteriores nem âncoras permanentes, então todas as âncoras saem do escore *menor* (3.6).
4. **Histórico.** Calcula o ângulo e o melhor ponto de cada tabela periférica (`situacao_das_tabelas`) e inicia `historico[k]` com esse par.

### 4.3 Fase 1: busca de cantos

Método: `_Execucao.fase1`. Repete os quatro passos abaixo enquanto a próxima geração couber em `frac_fase1` do orçamento. Ao fim de cada geração, chama `callback` com a união das tabelas.

**Passo 1. Gerar filhos.** Métodos: `passo1_filhos_das_tabelas` e `gera_filhos`.

1. Para cada tabela $k$, calcula a nota (3.4) dos seus membros na direção $w_k$. A normalização é a da geração anterior.
2. Sorteia $\mu$ pares de pais por torneio binário dentro da tabela: dois membros são sorteados e fica o de menor nota.
3. Cada par é trocado, com probabilidade `p_aleatorio`, por dois indivíduos sorteados da união de todas as tabelas. Isso mistura regiões e ajuda a sair de fronteiras locais.
4. Aplica SBX e mutação polinomial. O SBX devolve dois filhos, e só o primeiro é usado, então cada tabela gera $\mu$ filhos.
5. Avalia os $(K+1) \cdot \mu$ filhos. Os candidatos da geração são os membros atuais mais os filhos, sem repetições (`uniao`).

**Passo 2. Escolher as novas âncoras.** Métodos: `passo2_e_3_novas_tabelas`, `atualiza_eixo` e `escolhe_ancoras_com_memoria`.

1. Se já se gastou o orçamento previsto para a próxima reestimativa, recalcula o eixo pelas extremidades (3.3).
2. Normaliza os candidatos (3.1). As âncoras permanentes também são normalizadas, com valores negativos cortados em 0, e viram as repulsoras.
3. As âncoras saem só dos factíveis, se houver pelo menos $K$ deles. Senão, saem de todos os candidatos, e a escolha é feita sem memória: todas as tabelas são tratadas como livres.
4. **Tabelas presas**, uma por vez em ordem de índice: atribui cada candidato à sua célula (3.5) e escolhe, dentro da célula da tabela, o candidato de maior escore *soma* (3.6). A âncora escolhida passa a repelir as seguintes.
5. **Tabelas livres e presas de célula vazia**, depois das presas: cada uma escolhe, entre todos os candidatos ainda não escolhidos, o de maior escore *menor* (3.6).

**Passo 3. Montar as tabelas.** Função: `monta_tabelas`.

1. Define as direções: $w_0 = e$ e $w_k$ igual ao vetor unitário da âncora $k$ (3.5).
2. Cada tabela recebe os $\mu$ candidatos de menor nota na sua direção (3.4), em ordem crescente de nota. O primeiro membro é a âncora.
3. Um mesmo ponto pode estar em várias tabelas, porque cada uma compara todos os candidatos.
4. Nenhuma tabela fica mais marcada como livre.

**Passo 4. Testar convergência.** Método: `passo4_testa_convergencia`.

Para cada tabela periférica $k$:

1. Se a tabela foi liberada na geração anterior, o histórico está vazio: recomeça com o par atual e não testa.
2. Atualiza o recorde: o maior entre o ângulo atual e o recorde anterior.
3. Atualiza o recordista: entre o melhor ponto atual e o recordista anterior, fica o de menor nota na direção atual.
4. Acrescenta o par (recordista, recorde) ao histórico.
5. Se o histórico passou de `JANELA` entradas, retira a mais antiga e aplica o critério de 3.7.
6. Se não houve progresso:
   - o recordista entra na lista de âncoras permanentes;
   - a direção dele é guardada como direção fixa da âncora permanente;
   - o histórico da tabela é esvaziado;
   - a tabela é marcada como livre para a próxima geração.

### 4.4 Transição

Método: `_Execucao.transicao`.

1. Junta as âncoras permanentes e os membros de todas as tabelas e calcula a primeira frente (`primeira_frente`).
2. Mantém só as âncoras permanentes que estão nessa frente. Uma âncora fixada cedo pode ter sido superada depois por um ponto das tabelas na mesma região. O número de descartadas vai em `info["permanentes_descartadas"]`.
3. A população principal $P$ da fase 2 começa como a união das tabelas com as âncoras que sobraram.
4. Calcula quantos filhos da fase 2 virão das tabelas: `round(frac_tabelas * N)`.

### 4.5 Fase 2: distribuição

Método: `_Execucao.fase2`. Repete as quatro etapas abaixo enquanto couberem $N$ avaliações. Ao fim de cada geração, chama `callback` com $P$.

**Etapa 1. Gerar filhos.** Método: `fase2_filhos`.

1. As tabelas geram filhos como no passo 1 da fase 1 (`gera_filhos`), mas sem avaliá-los ainda.
2. Desses, sorteia `round(frac_tabelas * N)`. Só esses são avaliados.
3. Os outros filhos, até completar $N$, vêm de pares sorteados de $P$, **sem torneio**, com SBX e mutação polinomial.
4. Avalia os filhos. O conjunto de filhos é chamado de $Q$.

**Etapa 2. Mover as tabelas.** Método: `fase2_atualiza_tabelas`.

1. Os candidatos são as tabelas, $P$ e $Q$, sem repetições.
2. Repete os passos 2 e 3 da fase 1, com a memória das direções e a repulsão das âncoras permanentes.
3. Não há teste de convergência: nenhuma tabela é liberada e nenhuma âncora nova é fixada.

**Etapa 3. Atualizar as âncoras permanentes.** Método: `fase2_atualiza_permanentes`.

1. Junta $P$, $Q$, as tabelas e as âncoras permanentes, e normaliza esse conjunto (3.1).
2. Para cada âncora permanente, calcula a nota de todos os pontos na direção fixa dela (3.4).
3. A âncora só é trocada se algum ponto tiver nota **estritamente menor** que a dela. Um ponto que a domina sempre tem nota menor, então a âncora nunca termina dominada por um ponto conhecido.

**Etapa 4. Selecionar os sobreviventes.** Métodos: `fase2_seleciona_sobreviventes` e `selecao_por_frentes`.

1. O conjunto de seleção é $P \cup Q$, mais o melhor ponto de cada tabela periférica e as âncoras permanentes, sem repetições.
2. Os protegidos são o melhor ponto de cada tabela periférica e as âncoras permanentes.
3. Ordena o conjunto por frentes (`frentes_com_restricao`): primeiro os factíveis, por dominância; depois os infactíveis, em níveis de violação crescente.
4. Frentes inteiras entram em ordem enquanto couberem nas $N$ vagas.
5. Na primeira frente que não cabe inteira:
   - os pontos das frentes anteriores e os protegidos dessa frente ficam garantidos;
   - os demais pontos da frente passam pelo truncamento angular (3.8) até restarem $N$ no total;
   - os pontos já garantidos não saem, mas contam como vizinhos no truncamento.
6. Se os pontos garantidos já passam de $N$, o truncamento não é aplicado: ficam os $N$ primeiros da lista, primeiro os das frentes anteriores e depois as âncoras, na ordem em que foram encontradas (`selecao_por_angulo`).
7. Os escolhidos formam a nova $P$.

### 4.6 Saída

Método: `_Execucao.resultado`. Devolve `(X, F, CV, info)` da população $P$ final. As chaves de `info` estão na seção 5.

---

## 5. Uso rápido

### Convenções

- `X`: variáveis em $[0,1]$, com forma `(n_pontos, n_var)`.
- `F`: objetivos minimizados, com forma `(n_pontos, n_obj)`.
- `CV`: violação de restrições, vetor de tamanho `n_pontos`. `CV <= 0` é factível. Sem restrições, devolva zeros.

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

X, F, CV, info = executa(avaliar=avaliar_problema, n_obj=2, n_var=10,
                         N=100, n_ger=200, seed=42)
```

### Chaves de `info`

| Chave | Descrição |
| --- | --- |
| `ancoras_X`, `ancoras_F` | Melhor ponto de cada tabela periférica ao fim, com uma linha por tabela ($K$ linhas). |
| `permanentes_X`, `permanentes_F` | Âncoras permanentes ao fim, depois da transição e das trocas da fase 2. |
| `permanentes_descartadas` | Quantas âncoras permanentes foram descartadas na transição por estarem dominadas. |
| `fim_fase1` | Avaliações gastas até o fim da fase 1. |
| `avaliacoes` | Total de avaliações gastas. |
| `K` | Número de tabelas periféricas usado. |

### `callback`

`callback(X, F, CV)` é chamado ao fim de cada geração. Na fase 1, recebe a união das tabelas; na fase 2, recebe a população $P$.

```python
historico_F = []

def registrar(X, F, CV):
    historico_F.append(F.copy())

executa(avaliar=avaliar_problema, n_obj=2, n_var=10, N=100, n_ger=200,
        seed=42, callback=registrar)
```

### Reprodutibilidade

`seed` inicializa o gerador `default_rng` do algoritmo e também o `np.random` global, usado pelos operadores genéticos. Com a mesma semente, a execução é a mesma. Efeito colateral: chamar `executa` reinicia o `np.random` global.

---

## 6. Parâmetros e constantes

### Parâmetros de `executa`

| Parâmetro | Padrão | Descrição |
| --- | --- | --- |
| `avaliar` | obrigatório | Recebe `X` em $[0,1]$ e devolve `(F, CV)`. |
| `n_obj` | obrigatório | Número de objetivos $M$. |
| `n_var` | obrigatório | Número de variáveis de decisão. |
| `N` | obrigatório | Tamanho da população. |
| `n_ger` | obrigatório | Número de gerações. O orçamento é $N \cdot (n_{ger}+1)$ avaliações. |
| `seed` | `0` | Semente. |
| `K` | `2 * n_obj` | Número de tabelas periféricas. |
| `rho` | `0.1` | Peso da soma na nota de Tchebycheff. |
| `p_aleatorio` | `0.1` | Probabilidade de um par de pais da fase 1 vir da união de todas as tabelas. |
| `frac_fase1` | `0.7` | Fração do orçamento dedicada à fase 1. |
| `frac_tabelas` | `0.1` | Fração dos filhos da fase 2 gerada pelas tabelas. |
| `intervalo_eixo` | `0.1` | Período, em fração do orçamento, da reestimativa do eixo central. |
| `callback` | `None` | Função chamada a cada geração com `(X, F, CV)`. |

### Constantes internas

| Constante | Valor | Papel |
| --- | --- | --- |
| `JANELA` | `40` | Gerações de histórico comparadas no teste de convergência. |
| `TOLERANCIA` | `1e-3` | Melhoria relativa mínima, em ângulo ou nota, para a tabela contar como em progresso. |

### Operadores genéticos

- SBX com probabilidade de cruzamento 0,9 e índice de distribuição 20, com limites $[0,1]$. Só o primeiro filho é usado.
- Mutação polinomial com probabilidade $1/n_{var}$ por variável e índice de distribuição 20, com limites $[0,1]$.

### Ajuste prático

- Fronteira com muitos vértices ou desconexa: aumente `K`. Cada tabela fica menor.
- Orçamento curto: reduza `frac_fase1` ou `JANELA`.
- Geometria simples e regular: um `frac_fase1` menor evita gastar avaliações em cantos triviais.

---

## 7. Complexidade e limitações

### Complexidade por geração

- Frentes de Pareto (`_frentes`): $O(n^2 M)$ em tempo e memória, com $n$ o tamanho do conjunto de seleção da fase 2.
- Fase 1: notas e ângulos custam $O((K+1) \cdot n_c \cdot M)$, com $n_c$ o número de candidatos.
- Truncamento angular: a matriz de ângulos custa $O(n_f^2 M)$, com $n_f$ o tamanho da frente truncada, mais a busca dos vizinhos a cada remoção.

### Limitações

- **Muitos objetivos:** a fração de pontos não-dominados cresce, o que encarece frentes e truncamento, e são necessárias mais tabelas.
- **Fronteiras regulares (simplexo):** métodos com vetores de referência fixos, como MOEA/D e NSGA-III, tendem a obter cobertura semelhante com menos sobrecarga.
- **Critério de convergência:** uma `JANELA` pequena pode fixar âncoras antes de convergirem; uma grande demais atrasa a liberação das tabelas. A transição descarta as que acabam dominadas.
- **Convergência:** o algoritmo pode terminar mais longe da fronteira que métodos que só buscam convergência, porque parte do orçamento vai para os cantos.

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
| Orquestração | `_Execucao`, `executa` |

Métodos de `_Execucao`, na ordem em que são chamados:

| Etapa | Métodos |
| --- | --- |
| Inicialização | `inicializa` |
| Fase 1 | `fase1`, `passo1_filhos_das_tabelas`, `passo2_e_3_novas_tabelas`, `passo4_testa_convergencia` |
| Transição | `transicao` |
| Fase 2 | `fase2`, `fase2_filhos`, `fase2_atualiza_tabelas`, `fase2_atualiza_permanentes`, `fase2_seleciona_sobreviventes` |
| Saída | `resultado` |
| Utilidades | `avalia`, `atualiza_eixo`, `membros_das_tabelas`, `objetivos_das_permanentes`, `permanentes_como_conjunto`, `conjunto` |

---

## 9. Referências

- **SBX:** Deb, K.; Agrawal, R. B. (1995). *Simulated Binary Crossover for Continuous Search Space.* Complex Systems, 9(2), 115–148.
- **Mutação polinomial:** Deb, K.; Goyal, M. (1996). *A Combined Genetic Adaptive Search (GeneAS) for Engineering Design.* Computer Science and Informatics, 26, 30–45.
- **Tchebycheff aumentada:** Steuer, R. E.; Choo, E. U. (1983). *An interactive weighted Tchebycheff procedure for multiple objective programming.* Mathematical Programming, 26, 326–344.
- **Viabilidade primeiro:** Deb, K. (2000). *An efficient constraint handling method for genetic algorithms.* Computer Methods in Applied Mechanics and Engineering, 186(2–4), 311–338.
- **Truncamento por k vizinhos:** Zitzler, E.; Laumanns, M.; Thiele, L. (2001). *SPEA2: Improving the Strength Pareto Evolutionary Algorithm.* TIK-Report 103, ETH Zurich.

Projeto de Iniciação Científica no ICMC/USP, por Luis Eduardo Aires Coimbra, sob orientação de Alexandre Botazzo Cláudio Delbem.