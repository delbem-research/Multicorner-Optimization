"""TabelasCantos: busca dos cantos da fronteira de Pareto por tabelas adaptativas.

Um canto é um ponto não-dominado cujo ângulo ao eixo central da fronteira é um máximo
local. O algoritmo tem duas fases.

Fase 1 (até frac_fase1 do orçamento): K + 1 tabelas seguem direções. A cada geração,
cada tabela gera filhos, troca a sua direção pela do candidato mais periférico da sua
célula e guarda os melhores pontos nessa direção. Uma tabela que para de progredir por
JANELA gerações fixa o seu melhor ponto como âncora permanente e é liberada para
procurar outra região.

Fase 2 (até o fim do orçamento): a população é espalhada pela fronteira, com seleção
por frentes e truncamento por vizinhos em ângulo; as âncoras são protegidas.

Ponto de entrada: executa(). Uso e parâmetros estão no README.

Convenções: as variáveis de decisão ficam em [0, 1]; F são os objetivos (todos
minimizados), uma linha por ponto; CV é a violação de restrição (CV <= 0 é factível);
F_transladado = (F - ideal) / escala.
"""
from collections import namedtuple

import numpy as np

# Teste de convergência da fase 1: uma tabela é fixada quando, em JANELA gerações, nem o
# recorde de ângulo nem a nota do melhor ponto melhoraram mais que TOLERANCIA
# (relativa).
JANELA = 40
TOLERANCIA = 1e-3


# Uma tabela: variáveis (X), objetivos (F) e violação (CV) dos membros, em ordem
# crescente de nota na direção da tabela. O primeiro membro é sempre o melhor.
Tabela = namedtuple("Tabela", ["X", "F", "CV"])


# ======================================================================================
# Operadores genéticos
# ======================================================================================


def sbx_crossover(pais_a, pais_b, pc=0.9, eta=20):
    """Cruzamento SBX com limites [0, 1].

    Cada par cruza com probabilidade pc e, dentro do par, cada variável cruza com
    probabilidade 0,5, desde que os pais difiram nela. Retorna os dois filhos; o
    algoritmo usa só o primeiro.
    """
    x1, x2 = np.minimum(pais_a, pais_b), np.maximum(pais_a, pais_b)
    dx = np.maximum(x2 - x1, 1e-14)
    u = np.random.rand(*pais_a.shape)

    def beta_q(beta):
        alpha = 2.0 - beta ** -(eta + 1)
        return np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))

    # Versão com limites: o fator de espalhamento de cada filho depende da distância do
    # par aos limites 0 e 1.
    c1 = np.clip(0.5 * (x1 + x2 - beta_q(1 + 2 * x1 / dx) * dx), 0, 1)
    c2 = np.clip(0.5 * (x1 + x2 + beta_q(1 + 2 * (1 - x2) / dx) * dx), 0, 1)
    # Troca as variáveis entre os dois filhos com probabilidade 0,5, para não haver viés
    # de posição.
    troca = np.random.rand(*pais_a.shape) < 0.5
    c1, c2 = np.where(troca, c2, c1), np.where(troca, c1, c2)
    # Uma variável só cruza se o par cruzar (probabilidade pc) e se os pais diferirem
    # nela.
    cruza = (np.random.rand(*pais_a.shape) < 0.5) & (np.abs(pais_a - pais_b) > 1e-14)\
            & (np.random.rand(pais_a.shape[0], 1) < pc)
    return np.where(cruza, c1, pais_a), np.where(cruza, c2, pais_b)


def polynomial_mutation(X, eta=20):
    """Mutação polinomial com limites [0, 1]: cada variável muta com probabilidade 1/n,
    com índice de distribuição eta.
    """
    muta = np.random.rand(*X.shape) < 1.0 / X.shape[1]
    u = np.random.rand(*X.shape)
    dq1 = (2 * u + (1 - 2 * u) * (1 - X) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    dq2 = 1 - (2 * (1 - u) + 2 * (u - 0.5) * X ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(muta, X + np.where(u < 0.5, dq1, dq2), X), 0, 1)


# ======================================================================================
# Dominância e frentes
# ======================================================================================


def _frentes(F):
    """Índice da frente não-dominada de cada ponto (0 é a primeira frente).

    Monta a matriz de dominância de uma vez e descasca as frentes. Custo O(n² M) em
    tempo e em memória.
    """
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=int)
    menor_ou_igual = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    # domina[a, b]: a é menor ou igual a b em todos os objetivos, e b não é menor ou
    # igual a a em todos, ou seja, a domina b.
    domina = menor_ou_igual & ~menor_ou_igual.T
    dominado_por = domina.sum(0)
    rank = np.full(n, -1)
    nivel = 0
    atual = np.flatnonzero(dominado_por == 0)
    # A frente atual são os pontos sem dominador restante. Ao retirá-la, desconta as
    # dominações que ela exercia; os já classificados ficam com -1 para não voltarem.
    while len(atual):
        rank[atual] = nivel
        dominado_por = dominado_por - domina[atual].sum(0)
        dominado_por[rank >= 0] = -1
        atual = np.flatnonzero(dominado_por == 0)
        nivel += 1
    return rank


def frentes_com_restricao(F, CV):
    """Frentes com restrição: os factíveis ordenados por dominância e, depois de todos
    eles, os infactíveis em níveis de violação crescente. Violações iguais ficam no
    mesmo nível.
    """
    rank = np.empty(len(F), dtype=int)
    factivel = CV <= 0
    if factivel.any():
        rank[factivel] = _frentes(F[factivel])
        proximo = rank[factivel].max() + 1
    else:
        proximo = 0
    if (~factivel).any():
        _, nivel = np.unique(CV[~factivel], return_inverse=True)
        rank[~factivel] = proximo + nivel
    return rank


# ======================================================================================
# Geometria e normalização
# ======================================================================================


def unitarios(V):
    """Divide cada linha pela própria norma, com piso de 1e-12 para vetores nulos."""
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def angulos(U, V):
    """Ângulos, em radianos, entre as linhas de U e as de V, que devem ser vetores
    unitários.
    """
    return np.arccos(np.clip(U @ V.T, -1, 1))


def ponto_ideal(F, CV):
    """Menor valor de cada objetivo entre os pontos factíveis; entre todos, se não
    houver factível.
    """
    factivel = CV <= 0
    return (F[factivel] if factivel.any() else F).min(axis=0)


def primeira_frente(F, CV):
    """Máscara dos pontos não-dominados entre os factíveis. Sem factíveis, marca os de
    menor violação.
    """
    factivel = CV <= 0
    mascara = np.zeros(len(F), dtype=bool)
    if factivel.any():
        G = F[factivel]
        menor_ou_igual = (G[:, None, :] <= G[None, :, :]).all(axis=2)
        domina = menor_ou_igual & ~menor_ou_igual.T
        mascara[np.flatnonzero(factivel)] = ~domina.any(axis=0)
    elif len(F):
        mascara = CV == CV.min()
    return mascara


def referencia(F, CV, frente=None):
    """Ponto ideal e escala para normalizar os objetivos.

    ideal: menor valor de cada objetivo entre os pontos factíveis. escala: maior valor
    de cada objetivo na primeira frente, menos o ideal, com piso de 1e-12. Usar a
    primeira frente, e não todos os pontos, evita que um ponto dominado e distante
    estique a escala. A máscara frente pode ser passada quando já é conhecida.

    Retorna (ideal, escala); normalize com (F - ideal) / escala.
    """
    ideal = ponto_ideal(F, CV)
    if frente is None:
        frente = primeira_frente(F, CV)
    escala = np.maximum(F[frente].max(axis=0) - ideal, 1e-12)
    return ideal, escala


def nota(F_transladado, CV, w, rho):
    """Nota de Tchebycheff aumentada de cada ponto na direção w; menor é melhor.

    g = max_i (F_i / w_i) + rho * soma_i F_i, com F já normalizado. O máximo põe o
    mínimo onde a direção w encontra a fronteira; a soma desempata pontos sobre a mesma
    direção, a favor do mais convergido.

    Um infactível recebe 1e12 + CV: perde para qualquer factível e, entre infactíveis,
    vence o de menor violação.
    """
    tchebycheff = (F_transladado / w).max(axis=1) + rho * F_transladado.sum(axis=1)
    return np.where(CV <= 0, tchebycheff, 1e12 + CV)


# ======================================================================================
# Fase 1: escolha das âncoras e montagem das tabelas
# ======================================================================================


def escolhe_ancoras_com_memoria(F_transladado, K, direcoes_antigas, livres, repulsoras, eixo=None):
    """Escolhe a âncora de cada uma das K tabelas periféricas e devolve os índices dos
    pontos escolhidos.

    Tabelas presas (com direção anterior e não liberadas) escolhem dentro da sua célula:
    os candidatos mais próximos, em ângulo, da sua direção anterior. Vence o maior
    escore soma: ângulo ao eixo, mais os ângulos às âncoras permanentes (repulsoras),
    mais os ângulos às âncoras já escolhidas nesta chamada.

    Tabelas livres, e as de célula vazia, escolhem entre todos: vence o maior ângulo ao
    eixo mais o menor ângulo a uma âncora permanente ou já escolhida. Assim uma tabela
    liberada salta para uma região periférica longe dos cantos já fixados.

    A ordem das escolhas importa: cada âncora escolhida empurra as seguintes para longe.
    """
    M = F_transladado.shape[1]
    U = unitarios(F_transladado)
    # Sem eixo informado, usa a diagonal (1, ..., 1) / sqrt(M). Na prática, executa
    # sempre informa o eixo.
    eixo = np.ones(M) / np.sqrt(M) if eixo is None else eixo
    ao_centro = angulos(U, eixo[None])[:, 0]
    # soma: escore das tabelas presas. menor: ângulo à âncora mais próxima, usado pelas
    # tabelas livres (infinito enquanto não há nenhuma).
    soma = ao_centro.copy()
    menor = np.full(len(U), np.inf)
    # As âncoras permanentes repelem: quanto mais longe delas, maior o escore.
    if len(repulsoras):
        A = angulos(U, repulsoras)
        soma += A.sum(axis=1)
        menor = A.min(axis=1)

    # Cada âncora escolhida passa a repelir as escolhas seguintes.
    def registra(nova):
        nonlocal soma, menor
        a_ = angulos(U, U[nova:nova + 1])[:, 0]
        soma = soma + a_
        menor = np.minimum(menor, a_)

    ancoras = [-1] * K
    escolhidas = []

    # Tabelas presas: as que têm direção anterior e não foram liberadas na geração
    # passada.
    presas = [k for k in range(K) if direcoes_antigas is not None and k not in livres]
    if presas:
        D = direcoes_antigas[presas]
        # Direções anteriores coincidentes (ângulo menor que 1e-6) formam uma só célula,
        # representada pela primeira delas.
        coincide = angulos(D, D) < 1e-6
        np.fill_diagonal(coincide, True)
        grupo = np.array([int(np.flatnonzero(coincide[i])[0]) for i in range(len(presas))])
        # Célula de cada candidato: a direção anterior mais próxima dele em ângulo.
        # Assim cada tabela só escolhe dentro da própria região e não invade a vizinha.
        celula = grupo[angulos(U, D).argmin(axis=1)]
        for i, k in enumerate(presas):
            candidatos = np.flatnonzero(celula == grupo[i])
            candidatos = candidatos[~np.isin(candidatos, escolhidas)]
            # Célula vazia: a tabela fica para a escolha gulosa abaixo.
            if len(candidatos) == 0:
                continue
            nova = int(candidatos[np.argmax(soma[candidatos])])
            ancoras[k] = nova
            escolhidas.append(nova)
            registra(nova)

    # Tabelas livres e de célula vazia: o ponto mais periférico e mais longe de todas as
    # âncoras.
    for k in range(K):
        if ancoras[k] >= 0:
            continue
        escore = ao_centro + np.where(np.isfinite(menor), menor, 0.0)
        escore[escolhidas] = -np.inf
        nova = int(np.argmax(escore))
        ancoras[k] = nova
        escolhidas.append(nova)
        registra(nova)
    return np.array(ancoras)


def monta_tabelas(X, F, CV, K, mu, rho, direcoes_antigas=None, livres=(), F_permanentes=None, eixo=None):
    """Escolhe as K + 1 direções e enche cada tabela com os mu melhores pontos nela.

    Entradas: os candidatos (X, F, CV), K, mu e rho; e, opcionalmente, as direções
    periféricas da geração anterior (para as células), as tabelas liberadas, os
    objetivos das âncoras permanentes e o eixo central.

    Retorna (direcoes, tabelas). direcoes tem K + 1 linhas: a 0 é o eixo central e as
    outras são os vetores unitários das âncoras. tabelas é uma lista de K + 1 Tabela,
    cada uma em ordem crescente de nota na sua direção.
    """
    M = F.shape[1]
    ideal, escala = referencia(F, CV)
    F_transladado = (F - ideal) / escala
    # Âncoras permanentes como direções. O corte em 0 cobre âncoras que ficaram abaixo
    # do ideal atual quando a normalização mudou.
    repulsoras = np.empty((0, M))
    if F_permanentes is not None and len(F_permanentes):
        repulsoras = unitarios(np.maximum((F_permanentes - ideal) / escala, 0))
    # As âncoras saem dos factíveis, se houver pelo menos K deles. Sem isso, saem de
    # todos os pontos, e sem memória das direções anteriores.
    factiveis = np.flatnonzero(CV <= 0)
    elegiveis = factiveis if len(factiveis) >= K else np.arange(len(F))
    antigas = direcoes_antigas if len(elegiveis) >= K else None
    eixo_central = np.ones(M) / np.sqrt(M) if eixo is None else eixo
    ancoras = elegiveis[escolhe_ancoras_com_memoria(F_transladado[elegiveis], K, antigas, set(livres), repulsoras, eixo=eixo_central)]
    # Tabela 0 segue o eixo central; as outras, as suas âncoras. Piso de 1e-6 por
    # componente, porque a nota divide por w.
    direcoes = np.vstack([eixo_central, np.maximum(unitarios(F_transladado[ancoras]), 1e-6)])
    tabelas = []
    # Cada tabela compara todos os candidatos, então um mesmo ponto pode estar em
    # várias. A ordenação é estável: o primeiro membro é o melhor.
    for w in direcoes:
        melhores = np.argsort(nota(F_transladado, CV, w, rho), kind="stable")[:mu]
        tabelas.append(Tabela(X[melhores], F[melhores], CV[melhores]))
    return direcoes, tabelas


def gera_filhos(tabelas, direcoes, mu, rho, p_aleatorio, rng, normalizacao=None):
    """Gera mu filhos por tabela, num total de (K + 1) * mu.

    Os pais saem de torneios binários pela nota, entre os membros da tabela, então os
    filhos nascem perto da direção dela. Cada par de pais é trocado, com probabilidade
    p_aleatorio, por dois indivíduos sorteados de todas as tabelas, o que mistura
    regiões e ajuda a sair de fronteiras locais.

    normalizacao: (ideal, escala) usada nas notas; se omitida, é calculada sobre a união
    das tabelas.
    """
    if normalizacao is None:
        normalizacao = referencia(np.vstack([t.F for t in tabelas]), np.concatenate([t.CV for t in tabelas]))
    ideal, escala = normalizacao
    # Junção dos membros de todas as tabelas, de onde saem os pais aleatórios.
    populacao = np.vstack([t.X for t in tabelas])
    filhos = []
    for k, tabela in enumerate(tabelas):
        notas = nota((tabela.F - ideal) / escala, tabela.CV, direcoes[k], rho)

        # Torneio binário: sorteia dois membros e fica com o de menor nota (no empate,
        # com o primeiro). Um torneio para cada pai.
        i, j = rng.integers(0, len(tabela.X), (2, mu))
        pais_a = tabela.X[np.where(notas[i] <= notas[j], i, j)].copy()
        i, j = rng.integers(0, len(tabela.X), (2, mu))
        pais_b = tabela.X[np.where(notas[i] <= notas[j], i, j)].copy()

        # Cada par é trocado com probabilidade p_aleatorio: 10% dos pares em média, e
        # não exatamente.
        for r in np.flatnonzero(rng.random(mu) < p_aleatorio):
            pais_a[r] = populacao[rng.integers(len(populacao))]
            pais_b[r] = populacao[rng.integers(len(populacao))]
        # O SBX devolve dois filhos; só o primeiro é usado.
        filho, _ = sbx_crossover(pais_a, pais_b)
        filhos.append(polynomial_mutation(filho))
    return np.vstack(filhos)


def uniao(*conjuntos):
    """Junta conjuntos (X, F, CV) e remove os pontos repetidos (mesmas variáveis)."""
    X, posicoes = np.unique(np.vstack([c[0] for c in conjuntos]), axis=0, return_index=True)
    F = np.vstack([c[1] for c in conjuntos])[posicoes]
    CV = np.concatenate([c[2] for c in conjuntos])[posicoes]
    return X, F, CV


# ======================================================================================
# Fase 1: teste de convergência e eixo central
# ======================================================================================


def situacao_das_tabelas(tabelas, eixo=None):
    """Foto das tabelas periféricas para o teste de convergência.

    Retorna (angulo_ao_centro, melhor_ponto, normalizacao): o ângulo, em graus, do
    melhor ponto de cada tabela periférica ao eixo; o (F, CV, X) desse ponto; e o
    (ideal, escala) da união das tabelas.
    """
    M = tabelas[0].F.shape[1]
    ideal, escala = referencia(np.vstack([t.F for t in tabelas]), np.concatenate([t.CV for t in tabelas]))
    perifericas = tabelas[1:]
    melhores = np.array([t.F[0] for t in perifericas])
    eixo_central = np.ones(M) / np.sqrt(M) if eixo is None else eixo
    angulo_ao_centro = np.degrees(angulos(unitarios((melhores - ideal) / escala), eixo_central[None])[:, 0])
    melhor_ponto = [(t.F[0], t.CV[0], t.X[0]) for t in perifericas]
    return angulo_ao_centro, melhor_ponto, (ideal, escala)


def nota_do_ponto(ponto, w, normalizacao, rho):
    """Nota de um único ponto (F, CV, ...) na direção w, com a normalização dada."""
    F, CV = ponto[0], ponto[1]
    ideal, escala = normalizacao
    return nota((F[None] - ideal) / escala, np.array([CV]), w, rho)[0]


def eixo_pelas_extremidades(F_extremidades, F, CV):
    """Novo eixo central: a direção da média das extremidades normalizadas (o melhor
    ponto de cada tabela periférica e as âncoras permanentes), com piso de 1e-6 por
    componente.
    """
    ideal, escala = referencia(F, CV)
    return unitarios(np.maximum(((F_extremidades - ideal) / escala).mean(axis=0), 1e-6)[None])[0]


# ======================================================================================
# Fase 2: seleção dos sobreviventes
# ======================================================================================


def selecao_por_frentes(F, CV, ancoras, n):
    """Escolhe n índices de F por frentes, protegendo as âncoras.

    Coloca frentes inteiras enquanto cabem. Na primeira frente que não cabe, os já
    escolhidos e as âncoras dessa frente são protegidos, e o resto passa pelo
    truncamento por k-NN angular. Se os protegidos não couberem nas vagas, usa
    selecao_por_angulo.
    """
    if n <= 0 or len(F) == 0:
        return []
    rank = frentes_com_restricao(F, CV)
    # Normaliza pela primeira frente, já conhecida pelas frentes.
    ideal, escala = referencia(F, CV, frente=(rank == 0))
    F_normalizado = (F - ideal) / escala
    escolhidos, r = [], 0
    while len(escolhidos) < n:
        frente = np.flatnonzero(rank == r); r += 1
        if len(frente) == 0:
            break
        # A frente inteira cabe: entra toda.
        if len(escolhidos) + len(frente) <= n:
            escolhidos += [int(f) for f in frente]
            continue
        # Primeira frente que não cabe: os protegidos vêm primeiro, depois o resto dela.
        # Os pontos das frentes anteriores entram protegidos, mas contam como vizinhos
        # no truncamento.
        na_frente = set(int(f) for f in frente)
        primeiros = list(dict.fromkeys(escolhidos + [a for a in ancoras if a in na_frente]))
        resto = [int(f) for f in frente if int(f) not in set(primeiros)]
        grupo = np.array(primeiros + resto)
        if len(primeiros) <= n:
            escolhidos = [int(i) for i in grupo[truncamento_knn_angular(F_normalizado[grupo], len(primeiros), n)]]
        else:
            escolhidos = [int(i) for i in grupo[selecao_por_angulo(F_normalizado[grupo], list(range(len(primeiros))), n)]]
    return escolhidos


def truncamento_knn_angular(F, n_protegidos, n, k=3):
    """Truncamento do SPEA2, medido em ângulos: mantém n dos pontos de F e devolve os
    índices mantidos.

    Os n_protegidos primeiros pontos nunca saem. A cada passo sai o ponto não protegido
    com o menor vetor (d1, d2, ..., dk) de ângulos aos k vizinhos mais próximos, em
    ordem lexicográfica, ou seja, o mais apertado. Depois de cada remoção, só os pontos
    que tinham o removido entre os k vizinhos têm a lista recalculada.
    """
    m = len(F)
    if m <= n:
        return np.arange(m)
    # Com poucas vagas, a versão simples recalcula os vizinhos do zero.
    if n <= k:
        return truncamento_knn_angular_simples(F, n_protegidos, n, k)
    # Matriz de ângulos entre todos os pares; a diagonal (o próprio ponto) não conta
    # como vizinho.
    U = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    D = np.arccos(np.clip(U @ U.T, -1, 1)); np.fill_diagonal(D, np.inf)
    # Os k vizinhos mais próximos de cada ponto, em ordem crescente de ângulo.
    viz = np.argpartition(D, k - 1, axis=1)[:, :k]
    dist = np.take_along_axis(D, viz, axis=1)
    o = np.argsort(dist, axis=1); viz = np.take_along_axis(viz, o, axis=1); dist = np.take_along_axis(dist, o, axis=1)
    vivo = np.ones(m, dtype=bool); restantes = m
    while restantes > n:
        cand = np.flatnonzero(vivo[n_protegidos:]) + n_protegidos
        chave = dist[cand]
        # lexsort usa a última chave como principal, por isso as colunas vão invertidas:
        # d1 decide, d2 e d3 desempatam. O removido deixa de ser vizinho de todos.
        r = cand[np.lexsort(tuple(chave[:, j] for j in range(k - 1, -1, -1)))[0]]
        vivo[r] = False; restantes -= 1; D[:, r] = np.inf
        # Recalcula só os vizinhos de quem tinha o removido na lista.
        afetados = np.flatnonzero(vivo & (viz == r).any(axis=1))
        if len(afetados):
            linhas = D[afetados]
            v = np.argpartition(linhas, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(linhas, v, axis=1); o = np.argsort(d, axis=1)
            viz[afetados] = np.take_along_axis(v, o, axis=1); dist[afetados] = np.take_along_axis(d, o, axis=1)
    return np.flatnonzero(vivo)


def truncamento_knn_angular_simples(F, n_protegidos, n, k=3):
    """Mesmo critério de truncamento_knn_angular, recalculando os vizinhos do zero a
    cada remoção. Usado quando há no máximo k vagas.
    """
    U = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    D = np.arccos(np.clip(U @ U.T, -1, 1)); np.fill_diagonal(D, np.inf)
    vivo = np.ones(len(F), dtype=bool)
    while vivo.sum() > n:
        cand = np.flatnonzero(vivo[n_protegidos:]) + n_protegidos
        Dc = D[np.ix_(cand, np.flatnonzero(vivo))]
        kk = min(k, Dc.shape[1] - 1)
        viz = np.sort(np.partition(Dc, kk, axis=1)[:, :kk + 1], axis=1)[:, :k]
        ordem = np.lexsort(tuple(viz[:, j] for j in range(viz.shape[1] - 1, -1, -1)))
        vivo[cand[ordem[0]]] = False
    return np.flatnonzero(vivo)


def selecao_por_angulo(F_normalizado, iniciais, n):
    """Seleção de reserva, usada quando há mais protegidos que vagas: escolhe n pontos
    espalhados em ângulo.

    Começa pelos iniciais (cortados em n) ou, sem nenhum, pelo ponto mais próximo do
    ideal. Depois acrescenta, um por vez, o ponto mais afastado em ângulo de todos os já
    escolhidos, isto é, o de menor maior cosseno.
    """
    U = unitarios(F_normalizado)
    escolhidos = list(dict.fromkeys(int(a) for a in iniciais))[:n]
    if len(escolhidos) >= n:
        return np.array(escolhidos[:n])
    if not escolhidos:
        escolhidos = [int(np.argmin(np.linalg.norm(F_normalizado, axis=1)))]
    maior_cosseno = (U @ U[escolhidos].T).max(axis=1)
    # 2.0 é maior que qualquer cosseno: marca os já escolhidos para não serem escolhidos
    # de novo.
    maior_cosseno[escolhidos] = 2.0
    while len(escolhidos) < n:
        novo = int(np.argmin(maior_cosseno))
        escolhidos.append(novo)
        maior_cosseno = np.maximum(maior_cosseno, U @ U[novo])
        maior_cosseno[novo] = 2.0
    return np.array(escolhidos)


# ======================================================================================
# Algoritmo completo
# ======================================================================================


def executa(avaliar, n_obj, n_var, N, n_ger, seed=0, K=None, rho=0.1, p_aleatorio=0.1,
            frac_fase1=0.7, frac_tabelas=0.1, intervalo_eixo=0.1, callback=None):
    """Executa o TabelasCantos.

    avaliar: função que recebe X (uma linha por ponto, variáveis em [0, 1]) e devolve
    (F, CV). n_obj, n_var: número de objetivos e de variáveis. N: tamanho da população.
    n_ger: número de gerações; o orçamento é N * (n_ger + 1) avaliações.

    seed: semente. K: tabelas periféricas (padrão 2 * n_obj). rho: peso da soma na nota.
    p_aleatorio: probabilidade de um par de pais vir de todas as tabelas. frac_fase1:
    fração do orçamento da fase 1. frac_tabelas: fração dos filhos da fase 2 que vem das
    tabelas. intervalo_eixo: o eixo central é reestimado a cada intervalo_eixo do
    orçamento. callback: chamada a cada geração com (X, F, CV) da população.

    Retorna (X, F, CV, info) da população final. info traz as âncoras, as âncoras
    permanentes, o fim da fase 1, as âncoras descartadas na transição, as avaliações
    gastas e K.
    """
    # ----------------------------------------------------------------------------------
    # Inicialização
    # ----------------------------------------------------------------------------------

    # rng sorteia o que é do algoritmo; np.random alimenta os operadores genéticos. A
    # mesma semente reproduz a mesma execução.
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    # K + 1 tabelas de mu pontos: a população da fase 1 pode ficar um pouco abaixo de N.
    K = 2 * n_obj if K is None else int(K)
    n_tabelas = K + 1
    mu = max(2, N // n_tabelas)
    orcamento = N * (n_ger + 1)
    avaliacoes = 0

    # Toda avaliação passa por aqui, para contar o orçamento gasto.
    def avalia(X):
        nonlocal avaliacoes
        F, CV = avaliar(X)
        avaliacoes += len(X)
        return np.asarray(F, float), np.asarray(CV, float).reshape(-1)


    # População inicial uniforme em [0, 1]^n.
    X = rng.random((n_tabelas * mu, n_var))
    F, CV = avalia(X)
    # Eixo central inicial: a direção do centroide de todos os pontos normalizados,
    # factíveis ou não. O piso de 1e-6 evita componente nula ou negativa.
    ideal_inicial, escala_inicial = referencia(F, CV)
    centroide = np.maximum(((F - ideal_inicial) / escala_inicial).mean(axis=0), 1e-6)
    eixo = centroide / np.linalg.norm(centroide)
    proxima_atualizacao = intervalo_eixo * orcamento

    # A cada intervalo_eixo do orçamento, o eixo vira a direção da média das
    # extremidades: o melhor ponto de cada tabela periférica e as âncoras permanentes.
    def atualiza_eixo(F_atual, CV_atual):
        nonlocal eixo, proxima_atualizacao
        if avaliacoes >= proxima_atualizacao:
            extremidades = [t.F[0] for t in tabelas[1:]] + [p[0] for p in permanentes]
            eixo = eixo_pelas_extremidades(np.array(extremidades), F_atual, CV_atual)
            # O laço cobre o caso de uma geração atravessar mais de um intervalo.
            while proxima_atualizacao <= avaliacoes:
                proxima_atualizacao += intervalo_eixo * orcamento
    # Primeiras tabelas: sem memória, todas as âncoras saem da escolha gulosa.
    direcoes, tabelas = monta_tabelas(X, F, CV, K, mu, rho, eixo=eixo)
    angulo_ao_centro, melhor_ponto, normalizacao = situacao_das_tabelas(tabelas, eixo=direcoes[0])
    # historico[k]: um par (recordista, recorde) por geração da tabela k.
    historico = [[(melhor_ponto[k], angulo_ao_centro[k])] for k in range(K)]
    # permanentes: âncoras fixadas, como (F, CV, X). livres: tabelas liberadas na
    # geração passada. direcoes_permanentes: a direção fixa de cada âncora permanente.
    permanentes = []
    livres = set()
    direcoes_permanentes = []


    # ----------------------------------------------------------------------------------
    # Fase 1: busca de cantos, até frac_fase1 do orçamento
    # ----------------------------------------------------------------------------------

    # Cada geração custa (K + 1) * mu avaliações; o laço para antes de passar de
    # frac_fase1 do orçamento.
    while avaliacoes + n_tabelas * mu <= frac_fase1 * orcamento:


        # Passo 1: filhos das tabelas. Os candidatos são os membros mais os filhos, sem
        # repetições.
        filhos = gera_filhos(tabelas, direcoes, mu, rho, p_aleatorio, rng, normalizacao=normalizacao)
        F_filhos, CV_filhos = avalia(filhos)
        candidatos = uniao(*[(t.X, t.F, t.CV) for t in tabelas], (filhos, F_filhos, CV_filhos))


        # Passos 2 e 3: eixo (se for a hora), novas direções e novos membros. As âncoras
        # permanentes repelem; as tabelas livres escolhem sem célula.
        F_perm = np.array([p[0] for p in permanentes]) if permanentes else None
        atualiza_eixo(candidatos[1], candidatos[2])
        direcoes, tabelas = monta_tabelas(*candidatos, K, mu, rho, direcoes_antigas=unitarios(direcoes[1:]),
                                          livres=livres, F_permanentes=F_perm, eixo=eixo)
        livres = set()


        # Passo 4: teste de convergência de cada tabela periférica.
        angulo_ao_centro, melhor_ponto, normalizacao = situacao_das_tabelas(tabelas, eixo=direcoes[0])
        for k in range(K):
            w = direcoes[k + 1]
            # Tabela liberada na geração passada: recomeça o histórico, sem teste.
            if not historico[k]:
                historico[k] = [(melhor_ponto[k], angulo_ao_centro[k])]
                continue
            # Recorde: o maior ângulo já alcançado (máximo acumulado). Recordista: o
            # melhor ponto pela nota, comparado com a normalização e a direção atuais.
            recordista_anterior, recorde_anterior = historico[k][-1]
            recorde = max(angulo_ao_centro[k], recorde_anterior)
            atual = melhor_ponto[k]
            recordista = atual if nota_do_ponto(atual, w, normalizacao, rho) <= nota_do_ponto(recordista_anterior, w, normalizacao, rho) else recordista_anterior
            historico[k].append((recordista, recorde))
            # Com mais de JANELA entradas, compara com o estado de JANELA gerações
            # atrás.
            if len(historico[k]) > JANELA:
                recordista_antigo, recorde_antigo = historico[k].pop(0)
                angulo_subiu = recorde - recorde_antigo > TOLERANCIA * abs(recorde_antigo)
                # As duas notas são recalculadas com a normalização e a direção atuais:
                # a escala muda a cada geração, e só assim a comparação é justa.
                nota_antiga = nota_do_ponto(recordista_antigo, w, normalizacao, rho)
                nota_melhorou = nota_antiga - nota_do_ponto(recordista, w, normalizacao, rho) > TOLERANCIA * abs(nota_antiga)
                # Nem o ângulo subiu nem a nota melhorou: o recordista vira âncora
                # permanente, com direção fixa, e a tabela é liberada para outra região.
                if not (angulo_subiu or nota_melhorou):
                    permanentes.append(recordista)
                    ideal_n, escala_n = normalizacao
                    direcoes_permanentes.append(np.maximum(unitarios(np.maximum((recordista[0][None] - ideal_n) / escala_n, 0))[0], 1e-6))
                    historico[k] = []
                    livres.add(k)

        # Registro da geração, usado pelo wrapper do moeabench.
        if callback is not None:
            callback(*uniao(*[(t.X, t.F, t.CV) for t in tabelas]))

    # ----------------------------------------------------------------------------------
    # Transição
    # ----------------------------------------------------------------------------------

    fim_fase1 = avaliacoes


    # Só passam as âncoras permanentes não-dominadas pelas tabelas ou por outras
    # âncoras.
    n_antes = len(permanentes)
    if permanentes:
        F_todos = np.vstack([np.array([p[0] for p in permanentes])] + [t.F for t in tabelas])
        CV_todos = np.concatenate([np.array([p[1] for p in permanentes])] + [t.CV for t in tabelas])
        na_frente = primeira_frente(F_todos, CV_todos)[:len(permanentes)]
        permanentes = [p for p, ok in zip(permanentes, na_frente) if ok]
        direcoes_permanentes = [w for w, ok in zip(direcoes_permanentes, na_frente) if ok]


    # União que ignora conjuntos vazios.
    def conjunto(*partes):
        partes = [p for p in partes if len(p[0])]
        return uniao(*partes)

    # Âncoras permanentes no formato (X, F, CV).
    def permanentes_como_conjunto():
        if not permanentes:
            return (np.empty((0, n_var)), np.empty((0, n_obj)), np.empty(0))
        return (np.array([p[2] for p in permanentes]), np.array([p[0] for p in permanentes]),
                np.array([p[1] for p in permanentes]))

    # ----------------------------------------------------------------------------------
    # Fase 2: distribuição, até o fim do orçamento
    # ----------------------------------------------------------------------------------

    # População principal inicial: as tabelas e as âncoras permanentes.
    P = conjunto(*[(t.X, t.F, t.CV) for t in tabelas], permanentes_como_conjunto())
    n_filhos_tabelas = int(round(frac_tabelas * N))
    # Cada geração custa N avaliações.
    while avaliacoes + N <= orcamento:

        # Filhos: frac_tabelas * N deles sorteados entre os que as tabelas produzem (só
        # esses são avaliados) e o resto de pares sorteados de P, sem torneio.
        filhos_tabelas = gera_filhos(tabelas, direcoes, mu, rho, p_aleatorio, rng)
        filhos_tabelas = filhos_tabelas[rng.permutation(len(filhos_tabelas))[:n_filhos_tabelas]]

        # O resto dos filhos (90%) vem de cruzamentos aleatórios entre os membros de P, sem torneio.
        i, j = rng.integers(0, len(P[0]), (2, N - len(filhos_tabelas)))
        filho, _ = sbx_crossover(P[0][i], P[0][j])
        filhos = np.vstack([filhos_tabelas, polynomial_mutation(filho)])
        F_filhos, CV_filhos = avalia(filhos)
        Q = (filhos, F_filhos, CV_filhos)


        # As tabelas continuam se movendo (passos 2 e 3), sem liberação nem novas
        # âncoras.
        candidatos = conjunto(*[(t.X, t.F, t.CV) for t in tabelas], P, Q)
        F_perm = np.array([p[0] for p in permanentes]) if permanentes else None
        atualiza_eixo(candidatos[1], candidatos[2])
        direcoes, tabelas = monta_tabelas(*candidatos, K, mu, rho, direcoes_antigas=unitarios(direcoes[1:]),
                                          livres=set(), F_permanentes=F_perm, eixo=eixo)


        # Cada âncora permanente só é trocada por um ponto com nota estritamente menor
        # na sua direção fixa. Um ponto que a domina sempre tem nota menor.
        R = conjunto(P, Q, *[(t.X, t.F, t.CV) for t in tabelas], permanentes_como_conjunto())
        ideal, escala = referencia(R[1], R[2])
        R_normalizado = (R[1] - ideal) / escala


        for p in range(len(permanentes)):
            w = direcoes_permanentes[p]
            notas_R = nota(R_normalizado, R[2], w, rho)
            melhor = int(np.argmin(notas_R))
            F_p, CV_p, X_p = permanentes[p]
            if notas_R[melhor] < nota((F_p[None] - ideal) / escala, np.array([CV_p]), w, rho)[0]:
                permanentes[p] = (R[1][melhor], R[2][melhor], R[0][melhor])


        # Seleção dos N sobreviventes: o melhor ponto de cada tabela e as âncoras
        # permanentes são protegidos.
        melhores_tabelas = (np.array([t.X[0] for t in tabelas[1:]]), np.array([t.F[0] for t in tabelas[1:]]),
                            np.array([t.CV[0] for t in tabelas[1:]]))
        S = conjunto(P, Q, melhores_tabelas, permanentes_como_conjunto())
        # Índices, em S, dos pontos protegidos, encontrados pelas variáveis.
        posicao = {S[0][k].tobytes(): k for k in range(len(S[0]))}
        ancoras = [posicao[x.tobytes()] for x in melhores_tabelas[0]] + [posicao[p[2].tobytes()] for p in permanentes]
        ancoras = list(dict.fromkeys(ancoras))
        escolhidos = np.array(selecao_por_frentes(S[1], S[2], ancoras, N))
        P = (S[0][escolhidos], S[1][escolhidos], S[2][escolhidos])

        if callback is not None:
            callback(*P)


    # ----------------------------------------------------------------------------------
    # Saída
    # ----------------------------------------------------------------------------------

    perifericas = tabelas[1:]
    info = dict(ancoras_X=np.array([t.X[0] for t in perifericas]),
                ancoras_F=np.array([t.F[0] for t in perifericas]),
                permanentes_X=np.array([p[2] for p in permanentes]) if permanentes else np.empty((0, n_var)),
                permanentes_F=np.array([p[0] for p in permanentes]) if permanentes else np.empty((0, n_obj)),
                fim_fase1=fim_fase1, permanentes_descartadas=n_antes - len(permanentes),
                avaliacoes=avaliacoes, K=K)
    return P[0], P[1], P[2], info