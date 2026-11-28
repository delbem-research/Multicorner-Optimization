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

* **Normalização robusta:** A cada passo, os objetivos são normalizados como $F_{\text{norm}} = (F - \text{ideal}) / \text{escala}$, onde o `ideal` é o mínimo entre os factíveis e a `escala` é medida apenas sobre a **primeira frente não-dominada** (evitando que pontos dominados distantes distorçam os ângulos).
* **Eixo central adaptativo:** Começa na direção do centroide inicial e é periodicamente reestimado (a cada `intervalo_eixo` do orçamento) como a média normalizada das extremidades conhecidas (melhor ponto de cada tabela periférica somado às âncoras permanentes).
* **Seleção dentro de cada tabela:** Cada tabela segue um vetor de direção unitário $w$ e classifica todos os candidatos pela **função de Tchebycheff aumentada** (menor é melhor):

$$g(F_{\text{norm}}, w) = \max_i \left( \frac{F_{\text{norm}, i}}{w_i} \right) + \rho \sum_i F_{\text{norm}, i}$$

O termo do máximo puxa a tabela exatamente na direção $w$; o termo $\rho$ desempata soluções colineares a favor das mais convergidas. Pontos infactíveis recebem penalidade $10^{12} + CV$.

### 3.2. Células angulares e repulsão

Para impedir que todas as tabelas corram para o mesmo canto, a escolha das novas direções periféricas separa as tabelas em dois estados:

* **Tabelas presas (com memória):** Cada candidato é atribuído à célula da direção anterior mais próxima dele em ângulo. A tabela só escolhe dentro da própria célula, maximizando a soma do ângulo ao eixo central com os ângulos às âncoras permanentes e às demais âncoras já escolhidas naquela geração.
* **Tabelas livres (recém-liberadas ou com célula vazia):** Podem escolher entre todos os candidatos. O escore soma o ângulo ao eixo central com o **menor ângulo** até qualquer âncora existente (permanente ou recém-escolhida), fazendo a tabela saltar para a ponta mais isolada da fronteira.

### 3.3. Detecção de estagnação e âncoras permanentes

Cada tabela periférica mantém um histórico deslizante de tamanho `JANELA` (padrão `40` gerações) com o seu maior ângulo já atingido e o seu melhor ponto pela nota de Tchebycheff.

Quando o histórico ultrapassa `JANELA` gerações, o estado atual é comparado com o de `JANELA` gerações atrás (com ambas as notas recalculadas sob a normalização e a direção atuais, garantindo comparação justa). Se **nem o recorde de ângulo subiu** nem **a nota melhorou** além da variação relativa `TOLERANCIA` (`1e-3`):

1. O melhor ponto do histórico é promovido a **âncora permanente**;
2. O histórico da tabela é zerado;
3. A tabela é marcada como **livre** para explorar outra região na geração seguinte.

### 3.4. Fase 2: Proteção de âncoras e truncamento angular

Na transição, âncoras permanentes que acabaram dominadas por soluções melhores são descartadas. A partir daí, a seleção ambiental de tamanho $N$ opera por frentes de dominância com proteção explícita:

* Frentes completas entram diretamente enquanto houver espaço.
* Na primeira frente que excede $N$, os indivíduos das frentes anteriores e as âncoras presentes nessa frente são **protegidos**.
* O excesso é eliminado pelo **truncamento angular por k-NN** (inspirado no SPEA2, mas usando distância angular em vez de euclidiana): a cada iteração, remove-se o ponto não protegido com o menor vetor ordenado $(d_1, d_2, d_3)$ de ângulos aos 3 vizinhos mais próximos.
* Caso o número de protegidos ultrapasse $N$, aciona-se uma seleção reserva gulosa que escolhe iterativamente o ponto com maior afastamento angular em relação aos já selecionados.

### 3.5. Componentes padrão adotados

* **Operadores genéticos:** Cruzamento SBX (`pc = 0.9`, `eta = 20`) e Mutação Polinomial (`pm = 1/n_var`, `eta = 20`) com limites em $[0, 1]$. Na Fase 1, os pais saem de torneios binários locais na tabela, mas cada par tem probabilidade `p_aleatorio` de ser substituído por pais sorteados de toda a população (evitando estagnação em ótimos locais).
* **Restrições:** Regra de viabilidade primeiro — qualquer solução factível ($CV \le 0$) domina qualquer infactível; infactíveis são ranqueados em ordem crescente de violação $CV$.

---

## 4. Uso Rápido

### Convenções de entrada e saída

* Variáveis de decisão `X` devem estar normalizadas no intervalo $[0, 1]$.
* Todos os objetivos `F` são **minimizados** (matriz com formato `(n_pontos, n_obj)`).
* A violação de restrição `CV` é um vetor de tamanho `n_pontos`, onde $CV \le 0$ indica solução factível (para problemas sem restrição, retorne um vetor de zeros).

### Exemplo em Python

```python
import numpy as np
from tabelas_cantos import executa

def avaliar_problema(X):
    # Exemplo simples (2 objetivos, sem restrições)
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

O retorno traz `(X, F, CV, info)` da população final, onde `info` contém metadados da execução (âncoras finais, âncoras permanentes encontradas, avaliações ao fim da Fase 1, âncoras descartadas na transição, total de avaliações gastas e `K`).

---

## 5. Parâmetros

### Parâmetros de `executa()`

| Parâmetro | Padrão | Descrição |
| --- | --- | --- |
| `avaliar` | *(obrigatório)* | Função que recebe `X` em $[0, 1]$ e retorna `(F, CV)`. |
| `n_obj` | *(obrigatório)* | Número de objetivos do problema ($M$). |
| `n_var` | *(obrigatório)* | Número de variáveis de decisão. |
| `N` | *(obrigatório)* | Tamanho alvo da população. |
| `n_ger` | *(obrigatório)* | Número de gerações; define o orçamento total como $N \times (n_{\text{ger}} + 1)$. |
| `seed` | `0` | Semente para reprodutibilidade completa. |
| `K` | `2 * n_obj` | Número de tabelas periféricas na Fase 1 (total de $K + 1$ tabelas de tamanho $\mu = \max(2, \lfloor N / (K + 1) \rfloor)$). |
| `rho` | `0.1` | Peso da soma na função de Tchebycheff aumentada. |
| `p_aleatorio` | `0.1` | Probabilidade de um par de pais na Fase 1 vir da união de todas as tabelas. |
| `frac_fase1` | `0.7` | Fração do orçamento dedicada à Fase 1 (busca de cantos). |
| `frac_tabelas` | `0.1` | Fração dos filhos da Fase 2 gerada a partir das tabelas. |
| `intervalo_eixo` | `0.1` | Frequência (em fração do orçamento) com que o eixo central é recalculado. |
| `callback` | `None` | Função opcional chamada a cada geração com `(X, F, CV)` (compatível com wrappers como `moeabench`). |

### Constantes internas da Fase 1

| Constante | Valor | Papel |
| --- | --- | --- |
| `JANELA` | `40` | Número de gerações sem progresso necessárias para fixar uma âncora permanente. |
| `TOLERANCIA` | `1e-3` | Melhoria relativa mínima (em ângulo ou nota) para considerar que a tabela ainda está progredindo. |