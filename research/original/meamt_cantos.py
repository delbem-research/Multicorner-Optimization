"""MEAMT por Cantos -- versao com cantos selecionados na populacao.

Nucleo em NumPy puro, independente do moeabench. O wrapper apenas fornece a
funcao de avaliacao e recebe o historico.

Algoritmo
---------
Fase 1 (fracao `frac_fase1` do orcamento):
    as 2m mascaras dos niveis 1 e m-1 sao refinadas isoladamente pelo criterio
    V2 (populacao de ~N/2m por mascara). A uniao delas, completada com
    individuos aleatorios, forma a populacao inicial da fase 2.

Fase 2, a cada geracao:
    1. N filhos por SBX + mutacao polinomial, pais sorteados na populacao;
    2. R = pais + filhos + arquivo de cantos (duplicatas removidas);
    3. cantos: para cada uma das 2^m - 1 mascaras, duas vagas -- o melhor de R
       por V0 e o melhor por V2 (um canto so e trocado por alguem melhor no
       mesmo criterio, porque o anterior esta em R);
    4. nadir estimado pelos cantos de nivel m-1; um canto de nivel 1 so entra se
       estender esse nadir;
    5. se houver mais de N/2 cantos distintos, a propria selecao por angulo
       escolhe entre eles o subconjunto mais espalhado, partindo dos de nivel m-1;
    6. selecao ambiental: dominancia com restricoes, solucoes dentro do nadir e
       selecao por angulo (ABS) com os cantos entrando primeiro.

Criterios das mascaras (S = objetivos ativos), com o ideal na origem:
    V0(x) = max_{i in S} f_i + 0.01 * sum_{todos} f_i
    V2(x) = max_{i in S} f_i + 0.01 * sum_{fora de S} f_i + 0.003 * sum_{i in S} f_i
Os dois sao estritamente crescentes em cada objetivo, entao o minimo deles sobre
qualquer conjunto nunca e dominado por outro membro do conjunto.

Restricoes: factivel sempre vence infactivel; entre infactiveis, vence a menor
violacao. Objetivos negativos: os criterios sao calculados sobre F - z_baixo,
com z_baixo = min(0, menor valor ja visto de cada objetivo), o que e o mesmo
que z = 0 quando os objetivos sao nao-negativos (DTLZ, MaF, WFG).
"""
import itertools
import numpy as np

PESO_ATIVOS_V2 = 3e-3
PESO_SOMA = 0.01


# --------------------------------------------------------------------- utilitarios
def mascaras(M, niveis=None):
    ks = range(1, M + 1) if niveis is None else sorted(set(niveis))
    return [S for k in ks for S in itertools.combinations(range(M), k)]


def matriz_ativos(ms, M):
    A = np.zeros((len(ms), M), dtype=bool)
    for i, S in enumerate(ms):
        A[i, list(S)] = True
    return A


def criterio(F, ACT, var, rho=None, rho_a=None):
    """F: (n, M) nao-negativo; ACT: (K, M). Devolve (K, n).
    rho: peso do termo de soma (padrao PESO_SOMA); rho_a: peso dos ativos em V2
    (padrao PESO_ATIVOS_V2)."""
    rho = PESO_SOMA if rho is None else rho
    rho_a = PESO_ATIVOS_V2 if rho_a is None else rho_a
    b = np.where(ACT[:, None, :], F[None], -np.inf).max(2)
    if var == "V0":
        return b + rho * F.sum(1)[None]
    inat = np.where(ACT[:, None, :], 0.0, F[None]).sum(2)
    at = np.where(ACT[:, None, :], F[None], 0.0).sum(2)
    return b + rho * inat + rho_a * at


def criterio_partes(F, ACT, var, rho, rho_a):
    """Mesmos termos de criterio(), separados: (termo principal, termo de desempate)."""
    b = np.where(ACT[:, None, :], F[None], -np.inf).max(2)
    if var == "V0":
        return b, np.broadcast_to(rho * F.sum(1)[None], b.shape)
    inat = np.where(ACT[:, None, :], 0.0, F[None]).sum(2)
    at = np.where(ACT[:, None, :], F[None], 0.0).sum(2)
    return b, rho * inat + rho_a * at


def ordem_lexicografica(P, S, tol=0.0):
    """P, S: (K, n). Devolve, por linha, a posicao de cada solucao na ordem
    lexicografica (primeiro P, depois S). Valores de P a menos de tol contam
    como empatados (P e arredondado para multiplos de tol)."""
    Pq = np.round(P / tol) if tol > 0 else P
    ordem = np.lexsort((S, Pq), axis=-1)
    pos = np.empty(P.shape, dtype=float)
    np.put_along_axis(pos, ordem, np.broadcast_to(np.arange(P.shape[1], dtype=float), P.shape), axis=1)
    return pos


def frentes(F):
    """Postos de nao-dominancia (0 = primeira frente), vetorizado."""
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=int)
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    dom = le & lt
    cnt = dom.sum(0)
    rank = np.full(n, -1)
    r = 0
    atual = np.flatnonzero(cnt == 0)
    while len(atual):
        rank[atual] = r
        cnt = cnt - dom[atual].sum(0)
        cnt[rank >= 0] = -1
        atual = np.flatnonzero(cnt == 0)
        r += 1
    return rank


def frentes_com_restricao(F, CV):
    """Factiveis ordenados em frentes; infactiveis depois, por violacao crescente."""
    rank = np.empty(len(F), dtype=int)
    fac = CV <= 0
    if fac.any():
        rank[fac] = frentes(F[fac])
        base = rank[fac].max() + 1
    else:
        base = 0
    if (~fac).any():
        _, nivel = np.unique(CV[~fac], return_inverse=True)
        rank[~fac] = base + nivel
    return rank


def sbx(A, B, rng, eta=20.0, pc=0.9):
    """SBX com limites (Deb e Agrawal), no dominio [0, 1] -- a mesma forma de
    tools.cxSimulatedBinaryBounded do DEAP e do PlatEMO. A versao sem limites
    seguida de corte NAO chega as pontas do DTLZ9 (medido: 17-22 graus contra
    2-3 graus com esta versao, alvo 0)."""
    x1, x2 = np.minimum(A, B), np.maximum(A, B)
    dx = np.maximum(x2 - x1, 1e-14)
    u = rng.random(A.shape)

    def beta_q(beta):
        alpha = 2.0 - beta ** -(eta + 1)
        return np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))

    c1 = np.clip(0.5 * (x1 + x2 - beta_q(1 + 2 * x1 / dx) * dx), 0, 1)
    c2 = np.clip(0.5 * (x1 + x2 + beta_q(1 + 2 * (1 - x2) / dx) * dx), 0, 1)
    troca = rng.random(A.shape) < 0.5
    c1, c2 = np.where(troca, c2, c1), np.where(troca, c1, c2)
    faz = (rng.random(A.shape) < 0.5) & (np.abs(A - B) > 1e-14) & (rng.random(A.shape[:-1] + (1,)) < pc)
    return np.where(faz, c1, A), np.where(faz, c2, B)


def mutacao_polinomial(X, rng, eta=20.0):
    """Mutacao polinomial com limites (Deb), probabilidade 1/D por variavel --
    a mesma forma de tools.mutPolynomialBounded."""
    m = rng.random(X.shape) < 1.0 / X.shape[-1]
    u = rng.random(X.shape)
    dq1 = (2 * u + (1 - 2 * u) * (1 - X) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    dq2 = 1 - (2 * (1 - u) + 2 * (u - 0.5) * X ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(m, X + np.where(u < 0.5, dq1, dq2), X), 0, 1)


def selecao_por_angulo(Fn, ancoras, n):
    """ABS: insere, um por vez, o candidato de maior angulo ao selecionado mais
    proximo (farthest-first). As ancoras entram primeiro. Fn: objetivos
    normalizados. Trabalha com cossenos: maximizar o angulo minimo = minimizar o
    maior cosseno."""
    U = Fn / np.maximum(np.linalg.norm(Fn, axis=1, keepdims=True), 1e-12)
    sel = list(dict.fromkeys(int(a) for a in ancoras))[:n]
    if len(sel) >= n:
        return np.array(sel[:n])
    if not sel:
        sel = [int(np.argmin(np.linalg.norm(Fn, axis=1)))]
    cmax = (U @ U[sel].T).max(1)
    cmax[sel] = 2.0
    while len(sel) < n:
        j = int(np.argmin(cmax))
        sel.append(j)
        cmax = np.maximum(cmax, U @ U[j])
        cmax[j] = 2.0
    return np.array(sel)


# --------------------------------------------------------------------- algoritmo
def executa(avaliar, n_obj, n_var, N, n_ger, seed=None, frac_fase1=0.3, mu_fase1=None,
            regra_cantos="mascaras", niveis_mascaras=None, normalizar=False, callback=None,
            ancora_estavel=0, callback_cantos=None, nadir_por="cantos",
            peso_soma=PESO_SOMA, peso_ativos_v2=None, vagas_lex=False,
            desempate="soma", tol_empate=0.0,
            promocao="mascaras", tau=10.0, K_promocao=10, atualizacao="dominancia", info=None,
            elite_k=0, frac_elite=0.0, elite_persistente=False, elite_vagas="todas",
            selecao_pais="aleatoria", n_candidatos=1, filtro_canto=None,
            remover_bordas=False, L_remocao=20, filtro_nadir=False, refino_cantos=0.0,
            regra_promocao="estabilidade", frac_candidato=0.1, operador_candidato="cruzamento", eps_soma=0.1,
            refino_decai=False, nadir_uniao=False, geracoes_confianca=0):
    """
    avaliar(X01) -> (F, CV): X01 em [0,1]^n_var (o wrapper converte para os
        limites do problema); F (n, M); CV (n,) >= 0 (0 = factivel).
    N: tamanho da populacao. n_ger: numero de geracoes -- o orcamento total e
        N * (n_ger + 1) avaliacoes, contando a populacao inicial.
    frac_fase1: fracao do orcamento para a fase 1.
    mu_fase1: populacao de cada mascara na fase 1 (padrao: N // 2m). No DTLZ9, as
        pontas so foram atingidas com ~24 mil avaliacoes por mascara (por
        exemplo 60 individuos x 400 geracoes); com ~5 mil, nenhuma divisao chegou.
    normalizar: se True, os criterios das mascaras usam cada objetivo dividido
        pela faixa do conjunto nao-dominado atual (origem mantida em zero). Na
        fase 1 a faixa e estimada com as populacoes de todas as mascaras juntas.
        Necessario em problemas com objetivos em escalas diferentes (MaF4, MaF5).
    ancora_estavel: K > 0 faz so os cantos que continuam os mesmos por K geracoes
        seguidas (em alguma vaga) entrarem como ancoras da selecao por angulo;
        os demais continuam no arquivo e competem normalmente. 0 = todos ancoras.
    nadir_por: "cantos" (nivel m-1 estendido pelo nivel 1) ou "nd" (maximo de cada
        objetivo no conjunto nao-dominado). Com "cantos", as solucoes alem de cantos
        que ainda nao chegaram as pontas ficam fora do nadir e sao descartadas.
    peso_soma: rho, peso do termo de soma nos criterios (padrao 0,01). Perto de uma
        ponta em que o objetivo ativo fica quase plano (DPF4, com objetivos ao
        quadrado) ou com escalas diferentes (MaF4), um rho grande faz o canto parar
        antes da ponta; 1e-4 corrigiu os dois casos nos testes.
    peso_ativos_v2: peso dos ativos em V2 (padrao 0,3 * peso_soma).
    promocao: "mascaras" (padrao: cantos pelas vagas de todas as mascaras) ou
        "angular" (cantos-base pelas mascaras de nivel 1 e m-1 e novos cantos
        promovidos pela soma das distancias angulares; veja _executa_angular).
        No modo "angular", valem frac_fase1, mu_fase1, peso_soma, peso_ativos_v2,
        tau, K_promocao, atualizacao, selecao_pais e callback; o nadir e sempre o do conjunto
        nao-dominado, e regra_cantos, niveis_mascaras, normalizar, ancora_estavel,
        nadir_por, vagas_lex, desempate, tol_empate e callback_cantos sao ignorados.
    elite_k, frac_elite: reproducao dirigida aos cantos (so no modo "mascaras").
        Para cada vaga, a elite sao as elite_k melhores solucoes da populacao (mais o
        arquivo) no criterio daquela vaga -- as mais proximas do alvo dela. Uma
        fracao frac_elite dos N filhos de cada geracao sai de cruzamentos dentro da
        elite de uma vaga sorteada; o resto, de pais sorteados na populacao. O numero
        de filhos, e portanto o orcamento, nao muda. 0 = desligado.
    elite_persistente: se True, as elites sao escolhidas em R (depois da avaliacao) e
        guardadas no arquivo, entao participam de R nas geracoes seguintes mesmo que
        a selecao por angulo nao as escolha -- como uma subpopulacao por vaga.
    n_candidatos: no modo "angular", quantos candidatos a canto sao acompanhados ao
        mesmo tempo (1 = um por vez, o comportamento original). Com mais de 1, os
        candidatos sao escolhidos gulosamente por maior soma de angulos, a mais de tau
        dos cantos e uns dos outros; cada um herda a idade do candidato anterior no
        mesmo cone (a menos de tau/2) e e promovido ao chegar a idade K.
    filtro_canto: no modo "angular" com um candidato, None (padrao), "estrito" ou
        "nao_estrito". O candidato so pode ser um ponto com menos direcoes ocupadas
        que todos os seus 2m vizinhos mais proximos ("estrito") ou no maximo tantas
        quanto o vizinho com menos ("nao_estrito"). Uma direcao (-f_i ou +f_i) esta
        ocupada se algum vizinho difere nela por mais de 1e-3 na escala normalizada.
    remover_bordas, L_remocao: no modo "angular", um canto promovido que falhar o teste
        estrito de direcoes ocupadas (menos direcoes que todos os 2m vizinhos) por
        L_remocao geracoes seguidas perde a protecao; a direcao dele fica bloqueada
        para novos candidatos por 2 * L_remocao geracoes. Os cantos-base nao sao afetados.
    filtro_nadir: no modo "angular", aplica na selecao o filtro do MaOEA-CS: o nadir e
        estimado pelos pontos nao-dominados mais proximos de cada eixo, estendido pelos
        minimos de cada objetivo, e solucoes alem dele (inclusive cantos) so entram se
        sobrar vaga. Evita manter solucoes extremas fora da fronteira real (MaF7 com
        muitos objetivos), ao custo de poder cortar pontas verdadeiras (DPF4).
    refino_cantos: no modo "angular", fracao dos N filhos de cada geracao gerada por
        mutacao em torno das ancoras (cantos-base e promovidos), com a mutacao da
        Eq. (10) do MaOEA-CS; o resto vem do cruzamento. 0 = desligado.
    nadir_uniao: com filtro_nadir, o nadir do filtro passa a ser o maximo entre o do
        MaOEA-CS e os cantos promovidos, e (na regra de estagnacao) o candidato pode
        avancar para pontos alem dele. Os cantos confiaveis "levam" o limite do filtro
        ate os extremos verdadeiros que alcancam.
    geracoes_confianca: com nadir_uniao, so os cantos promovidos que estao ha pelo menos
        esse numero de geracoes sem serem trocados por um dominador entram no nadir.
        0 = todos os promovidos.
    refino_decai: se True, a fracao de refinamento comeca em refino_cantos e cai
        linearmente ate zero no fim da fase 2.
    regra_promocao: no modo "angular" com um candidato, "estabilidade" (padrao: promove
        o candidato que fica na mesma direcao por K_promocao geracoes) ou "estagnacao":
        o candidato recebe uma fracao frac_candidato dos filhos (operador_candidato:
        "cruzamento" com um pai aleatorio, ou "mutacao" pela Eq. (10)); a cada geracao,
        se algum nao-dominado o domina, ele e trocado pelo dominador; senao, se algum
        nao-dominado a menos de tau graus dele (e dentro do nadir, com filtro_nadir)
        tem soma de angulos maior por mais de eps_soma graus, e trocado por ele; em
        ambos os casos a contagem zera. Sem melhora, a contagem aumenta; com
        K_promocao geracoes sem melhora, o candidato e promovido.
    selecao_pais: "aleatoria" (padrao) ou "periferia": na fase 2, cada pai e escolhido
        por torneio binario; vence quem tem a maior soma das distancias angulares aos
        cantos da geracao anterior (factivel vence infactivel). Vale nos dois modos.
    elite_vagas: "todas" ou "lex" (so as vagas lexicograficas, que exigem vagas_lex).
    tau: limiar angular (graus) para um candidato ser elegivel e para a
        estabilidade (tau/2). So no modo "angular".
    K_promocao: geracoes seguidas na mesma direcao para promover o candidato.
    atualizacao: "dominancia" (padrao), "periferia" (troca pelo nao-dominado do cone com
        maior soma de angulos aos cantos: o ponto pode deslizar para fora ao longo da
        fronteira) ou "cone_ideal", no modo "angular".
    info: dicionario opcional; no modo "angular", recebe o historico de promocoes.
    desempate: "soma" (padrao: criterio = maximo dos ativos + termo de soma) ou
        "lexicografico" (compara so o maximo dos ativos; o termo de soma so decide
        quando o maximo empata). No lexicografico, o valor absoluto de rho nao
        importa, so a proporcao entre inativos e ativos em V2.
    tol_empate: no modo lexicografico, maximos a menos de tol_empate (na escala
        dos objetivos) contam como empatados. 0 = so empates exatos.
    vagas_lex: se True, acrescenta, para cada mascara S e cada objetivo inativo j, uma
        vaga com o criterio L_j = max_S f + rho * f_j + 1e-6 * soma(f). Resolve empates
        em que a soma dos objetivos e constante (borda inferior do DTLZ8): entre os
        pontos com o maximo minimo, escolhe o de menor f_j.
    callback_cantos(F_cantos, idade): opcional, chamado a cada geracao da fase 2.
    regra_cantos: "mascaras" (proposta) ou "maoeacs" (distancia ao eixo e
        minimo de cada objetivo, para comparacao).
    niveis_mascaras: niveis usados na fase 2 (padrao: todos ate 10 objetivos;
        acima disso, 1, 2, m-2 e m-1, porque 2^m - 1 mascaras fica caro).
    callback(X01, F, CV, rank, n_cantos): chamado uma vez por geracao.
    Devolve (X01, F, CV) da populacao final.
    """
    if promocao == "angular":
        PX, PF, PCV, hist = _executa_angular(
            avaliar, n_obj, n_var, N, n_ger, seed=seed, frac_fase1=frac_fase1, mu_fase1=mu_fase1,
            peso_soma=peso_soma, peso_ativos_v2=peso_ativos_v2, tau=tau, K=K_promocao,
            atualizacao=atualizacao, callback=callback, selecao_pais=selecao_pais,
            n_candidatos=n_candidatos, filtro_canto=filtro_canto,
            remover_bordas=remover_bordas, L_remocao=L_remocao, filtro_nadir=filtro_nadir,
            refino_cantos=refino_cantos, regra_promocao=regra_promocao, frac_candidato=frac_candidato,
            operador_candidato=operador_candidato, eps_soma=eps_soma, refino_decai=refino_decai,
            nadir_uniao=nadir_uniao, geracoes_confianca=geracoes_confianca)
        if info is not None:
            info.update(hist)
        return PX, PF, PCV
    if promocao != "mascaras":
        raise ValueError("promocao deve ser 'mascaras' ou 'angular'")

    M, D = n_obj, n_var
    rng = np.random.default_rng(seed)
    maxfe = N * (n_ger + 1)
    fes = 0
    z_baixo = np.zeros(M)

    def aval(X):
        nonlocal fes, z_baixo
        F, CV = avaliar(X)
        F = np.asarray(F, dtype=float)
        CV = np.asarray(CV, dtype=float).reshape(-1)
        fes += len(X)
        z_baixo = np.minimum(z_baixo, F.min(0))
        return F, CV

    escala = np.ones(M)

    def atualiza_escala(F, CV):
        nonlocal escala
        if not normalizar:
            return
        r = frentes_com_restricao(F, CV)
        Fn = F[r == 0] - z_baixo
        escala = np.maximum(Fn.max(0), 1e-12)

    rho_a = 0.3 * peso_soma if peso_ativos_v2 is None else peso_ativos_v2

    def chave(F, CV, ACT, var):
        if desempate == "lexicografico":
            P, S = criterio_partes((F - z_baixo) / escala, ACT, var, peso_soma, rho_a)
            fac = CV <= 0
            if fac.any():
                P = np.where(fac[None, :], P, np.inf); S = np.where(fac[None, :], S, np.inf)
            else:
                P = np.broadcast_to(CV[None, :], P.shape).copy(); S = np.zeros_like(P)
            return ordem_lexicografica(P, np.asarray(S, dtype=float), tol_empate)
        c = criterio((F - z_baixo) / escala, ACT, var, peso_soma, rho_a)
        fac = CV <= 0
        if fac.any():                                  # factivel sempre vence
            c = np.where(fac[None, :], c, np.inf)
        else:                                          # ninguem factivel: menor violacao
            c = np.broadcast_to(CV[None, :], c.shape).copy()
        return c

    # ---------------- fase 1: refino isolado dos niveis 1 e m-1 por V2
    m1 = mascaras(M, {1, M - 1})
    A1 = matriz_ativos(m1, M)
    K = len(m1)
    mu = max(4, N // K) if mu_fase1 is None else int(mu_fase1)
    X = rng.random((K, mu, D))
    F, CV = aval(X.reshape(-1, D))
    F = F.reshape(K, mu, M); CV = CV.reshape(K, mu)
    ar = np.arange(K)[:, None]
    ger1 = max(0, int(frac_fase1 * maxfe) // (K * mu) - 1)

    def chaves_fase1(F, CV):
        atualiza_escala(F.reshape(-1, M), CV.reshape(-1))
        return np.stack([chave(F[i], CV[i], A1[i:i + 1], "V2")[0] for i in range(K)])

    for _ in range(ger1):
        if fes + K * mu > maxfe:
            break
        k = chaves_fase1(F, CV)

        def torneio():
            i, j = rng.integers(0, mu, (2, K, mu))
            return np.where(k[ar, i] <= k[ar, j], i, j)

        C, _ = sbx(X[ar, torneio()], X[ar, torneio()], rng)
        C = mutacao_polinomial(C, rng)
        FC, CVC = aval(C.reshape(-1, D))
        X2 = np.concatenate([X, C], 1)
        F2 = np.concatenate([F, FC.reshape(K, mu, M)], 1)
        CV2 = np.concatenate([CV, CVC.reshape(K, mu)], 1)
        o = np.argsort(chaves_fase1(F2, CV2), 1)[:, :mu]
        X, F, CV = X2[ar, o], F2[ar, o], CV2[ar, o]
        if callback is not None:
            PX, PF, PC = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
            callback(PX, PF, PC, frentes_com_restricao(PF, PC), 0)

    PX, PF, PCV = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
    if len(PX) < N and fes + (N - len(PX)) <= maxfe:
        XR = rng.random((N - len(PX), D))
        FR, CR = aval(XR)
        PX, PF, PCV = np.vstack([PX, XR]), np.vstack([PF, FR]), np.concatenate([PCV, CR])
    elif len(PX) > N:
        o = rng.choice(len(PX), N, replace=False)
        PX, PF, PCV = PX[o], PF[o], PCV[o]

    # ---------------- fase 2
    if niveis_mascaras is None:
        niveis_mascaras = range(1, M + 1) if M <= 10 else {1, 2, M - 2, M - 1}
    todas = mascaras(M, niveis_mascaras)
    AT = matriz_ativos(todas, M)
    nivel = AT.sum(1)
    LEX_K = np.array([k for k in range(len(todas)) for j in range(M) if not AT[k, j]], dtype=int)
    LEX_J = np.array([j for k in range(len(todas)) for j in range(M) if not AT[k, j]], dtype=int)

    def chave_lex(F, CV):
        Fz = (F - z_baixo) / escala
        b = np.where(AT[LEX_K][:, None, :], Fz[None], -np.inf).max(2)
        if desempate == "lexicografico":
            S = Fz[:, LEX_J].T + 1e-6 * Fz.sum(1)[None]
            fac = CV <= 0
            if fac.any():
                b = np.where(fac[None, :], b, np.inf); S = np.where(fac[None, :], S, np.inf)
            else:
                b = np.broadcast_to(CV[None, :], b.shape).copy(); S = np.zeros_like(b)
            return ordem_lexicografica(b, S, tol_empate)
        c = b + peso_soma * Fz[:, LEX_J].T + 1e-6 * Fz.sum(1)[None]
        fac = CV <= 0
        if fac.any():
            return np.where(fac[None, :], c, np.inf)
        return np.broadcast_to(CV[None, :], c.shape).copy()
    def criterios_elite(F, CV):
        linhas = []
        if elite_vagas != "lex":
            linhas += [chave(F, CV, AT, "V0"), chave(F, CV, AT, "V2")]
        if vagas_lex and len(LEX_K):
            linhas.append(chave_lex(F, CV))
        return np.vstack(linhas) if linhas else np.zeros((0, len(F)))

    elites_guardadas = None
    cantos_ant = None          # (F dos cantos, ideal, nadir) da geracao anterior, para o torneio

    def escolhe_pais(n):
        if selecao_pais != "periferia" or cantos_ant is None:
            return rng.integers(0, len(PX), (2, n))
        Fc, z0, n0 = cantos_ant
        esc0 = np.maximum(n0 - z0, 1e-12)
        U = (PF - z0) / esc0; U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        V = (Fc - z0) / esc0; V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        soma = np.degrees(np.arccos(np.clip(U @ V.T, -1, 1))).sum(1)
        soma = np.where(PCV <= 0, soma, -1e9 - PCV)      # factivel vence; entre infactiveis, menor violacao
        i, j = rng.integers(0, len(PX), (2, 2, n))
        return np.where(soma[i] >= soma[j], i, j)
    arqX = np.zeros((0, D)); arqF = np.zeros((0, M)); arqC = np.zeros(0)
    n_cantos = 0
    idade_vaga = {}           # vaga -> (solucao que a ocupa, geracoes seguidas)

    while fes + N <= maxfe:
        # ----- reproducao
        n_el = 2 * (int(round(frac_elite * N)) // 2) if (elite_k > 0 and frac_elite > 0) else 0
        n_un = N - n_el
        pa, pb = escolhe_pais((n_un + 1) // 2)
        c1, c2 = sbx(PX[pa], PX[pb], rng)
        QX = mutacao_polinomial(np.vstack([c1, c2]), rng)[:n_un]
        if n_el > 0:
            if elite_persistente and elites_guardadas is not None:
                GX, validas = elites_guardadas
            else:
                GX = np.vstack([PX, arqX]); GF = np.vstack([PF, arqF]); GC = np.concatenate([PCV, arqC])
                crit = criterios_elite(GF, GC)
                elites = np.argsort(crit, 1)[:, :elite_k]
                validas = [e[np.isfinite(crit[v, e])] for v, e in enumerate(elites)]
            validas = [e for e in validas if len(np.unique(e)) >= 2]
            if validas:
                ea, eb = [], []
                for _ in range(n_el // 2):
                    e = validas[rng.integers(len(validas))]
                    i, j = rng.choice(e, 2, replace=False); ea.append(i); eb.append(j)
                d1, d2 = sbx(GX[ea], GX[eb], rng)
                QX = np.vstack([QX, mutacao_polinomial(np.vstack([d1, d2]), rng)])
            else:
                pa, pb = rng.integers(0, len(PX), (2, n_el // 2))
                d1, d2 = sbx(PX[pa], PX[pb], rng)
                QX = np.vstack([QX, mutacao_polinomial(np.vstack([d1, d2]), rng)])
        QF, QC = aval(QX)
        RX = np.vstack([PX, QX, arqX]); RF = np.vstack([PF, QF, arqF]); RC = np.concatenate([PCV, QC, arqC])
        RX, ui = np.unique(RX, axis=0, return_index=True)
        RF, RC = RF[ui], RC[ui]
        rank = frentes_com_restricao(RF, RC)
        nd = np.flatnonzero(rank == 0)
        F1 = RF[nd]

        # ----- cantos
        atualiza_escala(RF, RC)
        if regra_cantos == "mascaras":
            cand, niv = [], []
            for var in ("V0", "V2"):
                cand += list(np.argmin(chave(RF, RC, AT, var), 1))
                niv += list(nivel)
            if vagas_lex and len(LEX_K):
                cand += list(np.argmin(chave_lex(RF, RC), 1))
                niv += list(nivel[LEX_K])
            cand = np.array(cand); niv = np.array(niv)
            nova = {}
            for v_, c_ in enumerate(cand):
                chave_x = RX[c_].tobytes()
                ant = idade_vaga.get(v_)
                nova[v_] = (chave_x, ant[1] + 1 if ant is not None and ant[0] == chave_x else 0)
            idade_vaga = nova
            idade_sol = {}
            for v_, c_ in enumerate(cand):
                idade_sol[int(c_)] = max(idade_sol.get(int(c_), 0), idade_vaga[v_][1])
            topo = cand[niv == M - 1] if (niv == M - 1).any() else cand
            nad = RF[topo].max(0)
            for f in RF[cand[niv == 1]]:               # nivel 1 so entra se estender o nadir
                if (f > nad + 1e-12).any():
                    nad = np.maximum(nad, f)
            cantos = np.array(list(dict.fromkeys([int(c) for c in topo] + [int(c) for c in cand])))
            n_anc = len(set(int(c) for c in topo))
        else:                                           # regra do MaOEA-CS
            dist = np.sqrt(np.maximum((F1 ** 2).sum(1, keepdims=True) - F1 ** 2, 0))
            P1 = nd[np.argmin(dist, 0)]; P2 = nd[np.argmin(F1, 0)]
            nad = RF[P1].max(0)
            extra = [int(p) for p in P2 if (RF[p] > nad + 1e-12).any()]
            for p in extra:
                nad = np.maximum(nad, RF[p])
            cantos = np.array(list(dict.fromkeys([int(p) for p in P1] + extra)))
            n_anc = M

        if nadir_por == "nd":
            nad = F1.max(0)
        zst = F1.min(0)
        esc = np.maximum(nad - zst, 1e-12)
        if len(cantos) > N // 2:                        # teto de N/2 cantos
            sub = selecao_por_angulo((RF[cantos] - zst) / esc, list(range(min(n_anc, len(cantos)))), N // 2)
            cantos = cantos[sub]
        n_cantos = len(cantos)
        arqX, arqF, arqC = RX[cantos].copy(), RF[cantos].copy(), RC[cantos].copy()
        cantos_ant = (RF[cantos].copy(), zst.copy(), nad.copy())
        if elite_persistente and elite_k > 0 and frac_elite > 0:
            crit = criterios_elite(RF, RC)
            if len(crit):
                el = np.argsort(crit, 1)[:, :elite_k]
                membros = np.unique(np.concatenate([e[np.isfinite(crit[v, e])] for v, e in enumerate(el)] + [np.array(cantos, int)]))
                mapa = {int(m): p for p, m in enumerate(membros)}
                validas_g = [np.array([mapa[int(i)] for i in e[np.isfinite(crit[v, e])]], int) for v, e in enumerate(el)]
                elites_guardadas = (RX[membros].copy(), validas_g)
                extra = np.setdiff1d(membros, np.array(cantos, int))
                arqX = np.vstack([arqX, RX[extra]]); arqF = np.vstack([arqF, RF[extra]]); arqC = np.concatenate([arqC, RC[extra]])
        if regra_cantos == "mascaras":
            idades = np.array([idade_sol.get(int(c_), 0) for c_ in cantos])
        else:
            idades = np.full(len(cantos), 10 ** 9)
        if callback_cantos is not None:
            callback_cantos(RF[cantos], idades)
        ancoras = cantos[idades >= ancora_estavel] if ancora_estavel > 0 else cantos

        # ----- selecao ambiental
        if len(nd) <= N:
            escolha = list(nd)
            r = 1
            while len(escolha) < N:
                fr = np.flatnonzero(rank == r); r += 1
                if len(fr) == 0:
                    break
                if len(escolha) + len(fr) <= N:
                    escolha += list(fr)
                else:
                    pool = np.array(escolha + list(fr))
                    s = selecao_por_angulo((RF[pool] - zst) / esc, list(range(len(escolha))), N)
                    escolha = list(pool[s])
            idx = np.array(escolha)
        else:
            dentro = nd[(RF[nd] <= nad + 1e-9).all(1)]
            fora = np.setdiff1d(nd, dentro)
            base = np.array(list(dict.fromkeys(list(ancoras) + list(cantos) + list(dentro))))
            if len(base) >= N:
                s = selecao_por_angulo((RF[base] - zst) / esc, list(range(len(ancoras))), N)
                idx = base[s]
            else:
                dfo = np.linalg.norm((RF[fora] - zst) / esc, axis=1)
                idx = np.concatenate([base, fora[np.argsort(dfo)[:N - len(base)]]])
        PX, PF, PCV = RX[idx], RF[idx], RC[idx]
        if callback is not None:
            callback(PX, PF, PCV, frentes_com_restricao(PF, PCV), n_cantos)

    return PX, PF, PCV


# ======================================================================
# Promocao angular de cantos (promocao="angular" em executa)
# ======================================================================
# Fase 1 igual a da versao por mascaras. Na fase 2, os cantos-base sao as vagas
# V0 e V2 das mascaras de nivel 1 e m-1; novos cantos sao promovidos pela soma
# das distancias angulares aos cantos atuais:
#   - candidato: entre as nao-dominadas a pelo menos tau graus de todos os cantos,
#     a de maior soma de angulos; fica no arquivo (participa de R), mas nao e ancora;
#   - estabilidade pela direcao: se o candidato da geracao cair a menos de tau/2
#     do anterior, a idade aumenta; com idade K, e promovido;
#   - atualizacao (padrao "dominancia"): um canto promovido so e trocado por uma
#     solucao nao-dominada que o domine, a mais proxima dele em angulo;
#   - teto de N/2: insercao gulosa pelo maximo do angulo minimo, a partir dos
#     cantos-base;
#   - nadir e ideal pelo conjunto nao-dominado.
def _unit(F, zst, nad):
    U = (F - zst) / np.maximum(nad - zst, 1e-12)
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def _ang(U, V):
    return np.degrees(np.arccos(np.clip(U @ V.T, -1, 1)))


def _executa_angular(avaliar, n_obj, n_var, N, n_ger, seed=None, frac_fase1=0.3, mu_fase1=None,
            peso_soma=0.01, peso_ativos_v2=None, tau=10.0, K=10, atualizacao="dominancia",
            callback=None, callback_cantos=None, selecao_pais="aleatoria", n_candidatos=1,
            filtro_canto=None, viz_k=None, eps_dir=1e-3, remover_bordas=False, L_remocao=20,
            filtro_nadir=False, refino_cantos=0.0, regra_promocao="estabilidade",
            frac_candidato=0.1, operador_candidato="cruzamento", eps_soma=0.1, refino_decai=False,
            nadir_uniao=False, geracoes_confianca=0):
    """atualizacao: "dominancia" (padrao) -- o canto promovido (e o candidato) so e
    trocado por uma solucao nao-dominada que o domine, a mais proxima dele em angulo;
    nunca e perdido. "cone_ideal" -- regra original: troca pela solucao do cone
    (angulo < tau/2) mais proxima do ideal; perde a protecao se for dominado com o cone
    vazio. Nos testes, "cone_ideal" puxou os cantos para o joelho da fronteira (DTLZ8)
    e perdeu os promovidos no DPF4."""
    M, D = n_obj, n_var
    rng = np.random.default_rng(seed)
    maxfe = N * (n_ger + 1)
    fes = 0
    z_baixo = np.zeros(M)
    rho_a = 0.3 * peso_soma if peso_ativos_v2 is None else peso_ativos_v2

    def aval(X):
        nonlocal fes, z_baixo
        F, CV = avaliar(X)
        F = np.asarray(F, float); CV = np.asarray(CV, float).reshape(-1)
        fes += len(X)
        z_baixo = np.minimum(z_baixo, F.min(0))
        return F, CV

    def chave(F, CV, ACT, var):
        c = criterio(F - z_baixo, ACT, var, peso_soma, rho_a)
        fac = CV <= 0
        if fac.any():
            return np.where(fac[None, :], c, np.inf)
        return np.broadcast_to(CV[None, :], c.shape).copy()

    # ================= fase 1 (igual ao meamt_cantos)
    m1 = mascaras(M, {1, M - 1}); A1 = matriz_ativos(m1, M); K1 = len(m1)
    mu = max(4, N // K1) if mu_fase1 is None else int(mu_fase1)
    ar = np.arange(K1)[:, None]
    X = rng.random((K1, mu, D)); F, CV = aval(X.reshape(-1, D))
    F = F.reshape(K1, mu, M); CV = CV.reshape(K1, mu)
    ger1 = max(0, int(frac_fase1 * maxfe) // (K1 * mu) - 1)

    def chaves_fase1(F, CV):
        return np.stack([chave(F[i], CV[i], A1[i:i + 1], "V2")[0] for i in range(K1)])

    for _ in range(ger1):
        if fes + K1 * mu > maxfe:
            break
        k = chaves_fase1(F, CV)

        def torneio():
            i, j = rng.integers(0, mu, (2, K1, mu))
            return np.where(k[ar, i] <= k[ar, j], i, j)

        C, _ = sbx(X[ar, torneio()], X[ar, torneio()], rng); C = mutacao_polinomial(C, rng)
        FC, CVC = aval(C.reshape(-1, D))
        X2 = np.concatenate([X, C], 1); F2 = np.concatenate([F, FC.reshape(K1, mu, M)], 1)
        CV2 = np.concatenate([CV, CVC.reshape(K1, mu)], 1)
        o = np.argsort(chaves_fase1(F2, CV2), 1)[:, :mu]
        X, F, CV = X2[ar, o], F2[ar, o], CV2[ar, o]
        if callback is not None:
            PX, PF, PC = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
            callback(PX, PF, PC, frentes_com_restricao(PF, PC), 0)

    PX, PF, PCV = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
    if len(PX) < N and fes + (N - len(PX)) <= maxfe:
        XR = rng.random((N - len(PX), D)); FR, CR = aval(XR)
        PX, PF, PCV = np.vstack([PX, XR]), np.vstack([PF, FR]), np.concatenate([PCV, CR])
    elif len(PX) > N:
        o = rng.choice(len(PX), N, replace=False); PX, PF, PCV = PX[o], PF[o], PCV[o]

    # ================= fase 2
    AB = A1                                     # mascaras dos cantos-base: niveis 1 e m-1
    prom = []                                   # cantos promovidos: lista de (x, f, cv)
    cand, idade = None, 0                       # candidato (x, f, cv) e idade
    cands = []                                  # modo com varios candidatos: lista de (x, idade)
    arqX, arqF, arqC = np.zeros((0, D)), np.zeros((0, M)), np.zeros(0)
    hist = dict(promocoes=[], perdas=0, fusoes=0, promovidos_F=[], remocoes=0)
    falhas = {}                 # canto promovido (bytes de x) -> geracoes seguidas falhando no teste estrito
    sem_melhora = {}            # canto promovido (bytes de x) -> geracoes seguidas sem ser trocado por um dominador
    tabu = []                   # (x do canto removido, geracao em que expira)
    kviz = 2 * M if viz_k is None else int(viz_k)

    def nadir_maoeacs(F1):
        dist_eixo = np.sqrt(np.maximum((F1 ** 2).sum(1, keepdims=True) - F1 ** 2, 0))
        nadf = F1[np.argmin(dist_eixo, 0)].max(0)
        for j in np.argmin(F1, 0):
            if (F1[j] > nadf).any():
                nadf = np.maximum(nadf, F1[j])
        return nadf

    def mut_eq10(Xb):
        alpha = 0.7 * (-(1.0 - fes / maxfe))
        msk = rng.random(Xb.shape) < 1.0 / D
        rnd = 0.5 * (rng.random(Xb.shape) - 0.5) * (1.0 - np.maximum(rng.random(Xb.shape), 1e-300) ** alpha)
        return np.clip(np.where(msk, Xb + rnd, Xb), 0, 1)

    def direcoes_ocupadas(Fn):
        """Para cada ponto, quantas das 2m direcoes (-f_i e +f_i) tem algum dos k
        vizinhos mais proximos (no espaco normalizado). Devolve (contagem, vizinhos)."""
        n = len(Fn)
        k = min(kviz, n - 1)
        if k < 1:
            return np.zeros(n, int), np.zeros((n, 0), int)
        Dm = np.sqrt(((Fn[:, None, :] - Fn[None, :, :]) ** 2).sum(2))
        np.fill_diagonal(Dm, np.inf)
        viz = np.argpartition(Dm, k - 1, axis=1)[:, :k]
        dif = Fn[viz] - Fn[:, None, :]
        cont = (dif < -eps_dir).any(1).sum(1) + (dif > eps_dir).any(1).sum(1)
        return cont, viz
    ger = 0

    cantos_ant = None          # (F dos cantos, ideal, nadir) da geracao anterior
    cantos_X_ant = None        # X das ancoras da geracao anterior (para o refinamento)
    fes_f2_ini = fes           # avaliacoes no inicio da fase 2 (para o decaimento do refinamento)

    def escolhe_pais(n):
        if selecao_pais != "periferia" or cantos_ant is None:
            return rng.integers(0, len(PX), (2, n))
        Fc, z0, n0 = cantos_ant
        U = _unit(PF, z0, n0); V = _unit(Fc, z0, n0)
        soma = _ang(U, V).sum(1)
        soma = np.where(PCV <= 0, soma, -1e9 - PCV)
        i, j = rng.integers(0, len(PX), (2, 2, n))
        return np.where(soma[i] >= soma[j], i, j)

    while fes + N <= maxfe:
        ger += 1
        fator_ref = max(0.0, 1.0 - (fes - fes_f2_ini) / max(maxfe - fes_f2_ini, 1)) if refino_decai else 1.0
        n_ref = int(round(refino_cantos * fator_ref * N)) if (refino_cantos > 0 and cantos_X_ant is not None and len(cantos_X_ant)) else 0
        n_cand = int(round(frac_candidato * N)) if (regra_promocao == "estagnacao" and cand is not None) else 0
        n_norm = N - n_ref - n_cand
        pa, pb = escolhe_pais((n_norm + 1) // 2)
        c1, c2 = sbx(PX[pa], PX[pb], rng)
        QX = mutacao_polinomial(np.vstack([c1, c2]), rng)[:n_norm]
        if n_cand > 0:
            xc = np.repeat(cand[0][None, :], n_cand, axis=0)
            if operador_candidato == "mutacao":
                QC_ = mut_eq10(xc)
            else:
                parc = PX[rng.integers(0, len(PX), (n_cand + 1) // 2)]
                d1, d2 = sbx(xc[:(n_cand + 1) // 2], parc, rng)
                QC_ = mutacao_polinomial(np.vstack([d1, d2]), rng)[:n_cand]
            QX = np.vstack([QX, QC_])
        if n_ref > 0:
            # refinamento dos cantos: mutacao da Eq. (10) do MaOEA-CS em torno de cada ancora
            base_r = cantos_X_ant[np.arange(n_ref) % len(cantos_X_ant)]
            QX = np.vstack([QX, mut_eq10(base_r)])
        QF, QC = aval(QX)
        RX = np.vstack([PX, QX, arqX]); RF = np.vstack([PF, QF, arqF]); RC = np.concatenate([PCV, QC, arqC])
        RX, ui = np.unique(RX, axis=0, return_index=True); RF, RC = RF[ui], RC[ui]
        pos = {RX[i].tobytes(): i for i in range(len(RX))}
        rank = frentes_com_restricao(RF, RC)
        nd = np.flatnonzero(rank == 0); F1 = RF[nd]
        zst, nad = F1.min(0), F1.max(0)
        esc = np.maximum(nad - zst, 1e-12)
        Und = _unit(F1, zst, nad)
        dist_ideal = np.linalg.norm((F1 - zst) / esc, axis=1)

        # ----- 2. cantos-base
        base = []
        for var in ("V0", "V2"):
            base += [int(i) for i in np.argmin(chave(RF, RC, AB, var), 1)]
        base = list(dict.fromkeys(base))

        # ----- 3. regra do cone
        def atualiza_cone(x):
            """Devolve o indice em R que passa a representar o canto x, ou None."""
            i = pos.get(x.tobytes())
            if atualizacao == "periferia" and cantos_ant is not None:
                ui_ = _unit(RF[i:i + 1], zst, nad)
                no_cone = np.flatnonzero(_ang(Und, ui_)[:, 0] < tau / 2)
                if len(no_cone) == 0:
                    return i if rank[i] == 0 else None
                V = _unit(cantos_ant[0], zst, nad)
                soma = _ang(Und[no_cone], V).sum(1)
                soma_i = _ang(ui_, V).sum(1)[0] if rank[i] == 0 else -np.inf
                k = int(np.argmax(soma))
                return int(nd[no_cone[k]]) if soma[k] > soma_i else i
            if atualizacao == "dominancia":
                if rank[i] == 0:
                    return i                                 # nao-dominado: continua
                domina = np.flatnonzero((F1 <= RF[i]).all(1) & (F1 < RF[i]).any(1))
                if len(domina) == 0:
                    return i                                 # (infactivel ou empate)
                ui_ = _unit(RF[i:i + 1], zst, nad)
                return int(nd[domina[np.argmin(_ang(Und[domina], ui_)[:, 0])]])
            ui_ = _unit(RF[i:i + 1], zst, nad)
            no_cone = np.flatnonzero(_ang(Und, ui_)[:, 0] < tau / 2)
            if len(no_cone) == 0:
                return i if rank[i] == 0 else None          # dominado e cone vazio: perde
            return int(nd[no_cone[np.argmin(dist_ideal[no_cone])]])

        novos = []
        falhas_j = {}
        conf_j = {}
        for (x, f, cv) in prom:
            j = atualiza_cone(x)
            if j is None:
                hist["perdas"] += 1
            else:
                novos.append(j)
                falhas_j[j] = max(falhas_j.get(j, 0), falhas.get(x.tobytes(), 0))
                igual = RX[j].tobytes() == x.tobytes()
                conf_j[j] = (sem_melhora.get(x.tobytes(), -1) + 1) if igual else 0
        novos = list(dict.fromkeys(novos))
        fundidos = []                                    # funde promovidos a menos de tau/2
        for j in sorted(novos, key=lambda j: np.linalg.norm((RF[j] - zst) / esc)):
            if all(_ang(_unit(RF[j:j + 1], zst, nad), _unit(RF[k:k + 1], zst, nad))[0, 0] >= tau / 2 for k in fundidos):
                fundidos.append(j)
            else:
                hist["fusoes"] += 1
        prom_idx = [j for j in fundidos if j not in base]
        if remover_bordas and prom_idx:
            cont, viz = direcoes_ocupadas((F1 - zst) / esc)
            pos_nd = {int(i): k for k, i in enumerate(nd)}
            manter = []
            for j in prom_idx:
                k = pos_nd.get(int(j))
                passa = k is not None and cont[k] < cont[viz[k]].min()
                fj = 0 if passa else falhas_j.get(j, 0) + 1
                if fj >= L_remocao:
                    hist["remocoes"] += 1
                    tabu.append((RX[j].copy(), ger + 2 * L_remocao))
                else:
                    manter.append(j); falhas_j[j] = fj
            prom_idx = manter
        tabu = [(x, g) for (x, g) in tabu if g > ger]

        # ----- 4. candidato(s)
        if n_candidatos > 1:
            cand_idx = None
            antigos = []
            for (xc, ida) in cands:
                j = atualiza_cone(xc)
                if j is not None:
                    antigos.append([j, ida, False])
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            A = _ang(Und, _unit(RF[cantos_idx], zst, nad))
            eleg = np.flatnonzero(A.min(1) >= tau)
            ordem = eleg[np.argsort(-A[eleg].sum(1))]
            escolhidos = []
            for e in ordem:
                if len(escolhidos) >= n_candidatos:
                    break
                if all(_ang(Und[e:e + 1], Und[k:k + 1])[0, 0] >= tau for k in escolhidos):
                    escolhidos.append(int(e))
            novos_cands = []
            for e in escolhidos:
                idx_e = int(nd[e]); ue = Und[e:e + 1]
                melhor, dmin = None, tau / 2
                for a in antigos:
                    if a[2]:
                        continue
                    d = _ang(ue, _unit(RF[a[0]:a[0] + 1], zst, nad))[0, 0]
                    if d < dmin:
                        melhor, dmin = a, d
                if melhor is not None:
                    melhor[2] = True
                    novos_cands.append([melhor[0], melhor[1] + 1])
                else:
                    novos_cands.append([idx_e, 0])
            cands_idx = []
            for (j, ida) in novos_cands:
                longe = True
                if prom_idx or base:
                    Uj = _unit(RF[j:j + 1], zst, nad)
                    longe = _ang(Uj, _unit(RF[list(dict.fromkeys(base + prom_idx))], zst, nad)).min() >= tau / 2
                if ida >= K and longe:
                    prom_idx.append(j); hist["promocoes"].append(ger)
                else:
                    cands_idx.append((j, ida))
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            cantos_ant = (RF[cantos_idx].copy(), zst.copy(), nad.copy())
            cands = [(RX[j].copy(), ida) for (j, ida) in cands_idx]
            extras_cand = [j for (j, _) in cands_idx]
            idade = max([ida for (_, ida) in cands_idx], default=0)
        else:
            extras_cand = None
        cand_idx = None if n_candidatos == 1 else None
        if n_candidatos == 1 and regra_promocao == "estagnacao":
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            Uc = _unit(RF[cantos_idx], zst, nad)
            A = _ang(Und, Uc); soma_nd = A.sum(1)
            if filtro_nadir:
                nadf_e = nadir_maoeacs(F1)
                conf_e = [j for j in prom_idx if conf_j.get(j, 0) >= geracoes_confianca]
                if nadir_uniao and conf_e:
                    nadf_e = np.maximum(nadf_e, RF[conf_e].max(0))
                aceit = (F1 <= nadf_e + 1e-9).all(1)
            else:
                aceit = np.ones(len(nd), bool)
            aceit_mov = np.ones(len(nd), bool) if nadir_uniao else aceit
            cand_idx = None
            i = pos.get(cand[0].tobytes()) if cand is not None else None
            if i is not None:
                ui_ = _unit(RF[i:i + 1], zst, nad); ang_c = _ang(Und, ui_)[:, 0]
                domina = (F1 <= RF[i]).all(1) & (F1 < RF[i]).any(1)
                if domina.any():                                  # 1. dominancia primeiro
                    k_ = np.flatnonzero(domina); cand_idx = int(nd[k_[np.argmin(ang_c[k_])]]); idade = 0
                else:                                             # 2. ponto mais para fora, perto do candidato
                    soma_c = _ang(ui_, Uc).sum()
                    viz_ = np.flatnonzero((ang_c < tau) & aceit_mov & (soma_nd > soma_c + eps_soma))
                    if len(viz_):
                        cand_idx = int(nd[viz_[np.argmax(soma_nd[viz_])]]); idade = 0
                    else:
                        cand_idx = i; idade += 1                  # 3. estagnou
                if cand_idx is not None and _ang(_unit(RF[cand_idx:cand_idx + 1], zst, nad), Uc).min() < tau / 2:
                    cand_idx, idade = None, 0                     # encostou num canto: descarta
                if cand_idx is not None and idade >= K:
                    prom_idx.append(cand_idx); hist["promocoes"].append(ger); hist["promovidos_F"].append(RF[cand_idx].copy())
                    cand_idx, idade = None, 0
            if cand_idx is None:                                  # novo candidato
                cantos_idx = list(dict.fromkeys(base + prom_idx))
                A = _ang(Und, _unit(RF[cantos_idx], zst, nad))
                eleg = np.flatnonzero((A.min(1) >= tau) & aceit)
                cand_idx = int(nd[eleg[np.argmax(A[eleg].sum(1))]]) if len(eleg) else None
                idade = 0
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            cantos_ant = (RF[cantos_idx].copy(), zst.copy(), nad.copy())
        elif n_candidatos == 1:
            if cand is not None:
                cand_idx = atualiza_cone(cand[0])
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            Uc = _unit(RF[cantos_idx], zst, nad)
            A = _ang(Und, Uc)
            elegiveis = np.flatnonzero(A.min(1) >= tau)
            if tabu and len(elegiveis):
                Ft = []
                for (xt, _) in tabu:
                    it = pos.get(xt.tobytes())
                    if it is not None:
                        Ft.append(RF[it])
                if Ft:
                    At = _ang(Und[elegiveis], _unit(np.array(Ft), zst, nad))
                    elegiveis = elegiveis[At.min(1) >= tau / 2]
            if filtro_canto is not None and len(elegiveis):
                cont, viz = direcoes_ocupadas((F1 - zst) / esc)
                minviz = cont[viz].min(1)
                passa = cont < minviz if filtro_canto == "estrito" else cont <= minviz
                elegiveis = elegiveis[passa[elegiveis]]
            novo = int(nd[elegiveis[np.argmax(A[elegiveis].sum(1))]]) if len(elegiveis) else None
            if novo is None:
                cand_idx, idade = None, 0
            elif cand_idx is not None and _ang(_unit(RF[novo:novo + 1], zst, nad), _unit(RF[cand_idx:cand_idx + 1], zst, nad))[0, 0] < tau / 2:
                idade += 1
            else:
                cand_idx, idade = novo, 0
            if cand_idx is not None and idade >= K:
                prom_idx.append(cand_idx); hist["promocoes"].append(ger); hist["promovidos_F"].append(RF[cand_idx].copy())
                cand_idx, idade = None, 0
            cantos_idx = list(dict.fromkeys(base + prom_idx))
            cantos_ant = (RF[cantos_idx].copy(), zst.copy(), nad.copy())

        # ----- 5. teto de N/2
        if len(cantos_idx) > N // 2:
            ordem = np.array(cantos_idx)
            s = selecao_por_angulo((RF[ordem] - zst) / esc, list(range(min(len(base), N // 2))), N // 2)
            ancoras = list(ordem[s])
        else:
            ancoras = cantos_idx
        cantos_X_ant = RX[list(ancoras)].copy() if len(ancoras) else None

        # arquivo: cantos-base, promovidos e candidato (este nao e ancora)
        prom = [(RX[j].copy(), RF[j].copy(), RC[j]) for j in prom_idx]
        falhas = {RX[j].tobytes(): falhas_j.get(j, 0) for j in prom_idx}
        sem_melhora = {RX[j].tobytes(): conf_j.get(j, 0) for j in prom_idx}
        cand = (RX[cand_idx].copy(), RF[cand_idx].copy(), RC[cand_idx]) if cand_idx is not None else None
        if tabu:
            RX_t = np.array([x for (x, _) in tabu])
            idx_t = [pos.get(x.tobytes()) for x in RX_t]
            idx_t = [i for i in idx_t if i is not None]
        else:
            idx_t = []
        if n_candidatos > 1:
            guardar = list(dict.fromkeys(cantos_idx + extras_cand + idx_t))
        else:
            guardar = list(dict.fromkeys(cantos_idx + ([cand_idx] if cand_idx is not None else []) + idx_t))
        arqX, arqF, arqC = RX[guardar].copy(), RF[guardar].copy(), RC[guardar].copy()
        hist["cantos_X"] = RX[cantos_idx].copy(); hist["cantos_F"] = RF[cantos_idx].copy()
        if callback_cantos is not None:
            callback_cantos(RF[base], RF[prom_idx] if prom_idx else np.zeros((0, M)),
                            RF[cand_idx] if cand_idx is not None else None, idade)

        # ----- 6. selecao ambiental
        if len(nd) <= N:
            escolha = list(nd); r = 1
            while len(escolha) < N:
                fr = np.flatnonzero(rank == r); r += 1
                if len(fr) == 0:
                    break
                if len(escolha) + len(fr) <= N:
                    escolha += list(fr)
                else:
                    pool = np.array(escolha + list(fr))
                    s = selecao_por_angulo((RF[pool] - zst) / esc, list(range(len(escolha))), N)
                    escolha = list(pool[s])
            idx = np.array(escolha)
        elif filtro_nadir:
            # filtro do MaOEA-CS: nadir pelos pontos mais proximos dos eixos (P1) e pelos
            # minimos de cada objetivo que o estendem (P2); quem passa do nadir so entra
            # se sobrar vaga, pelos mais proximos do ideal
            dist_eixo = np.sqrt(np.maximum((F1 ** 2).sum(1, keepdims=True) - F1 ** 2, 0))
            P1 = np.argmin(dist_eixo, 0); nadf = F1[P1].max(0)
            for j in np.argmin(F1, 0):
                if (F1[j] > nadf).any():
                    nadf = np.maximum(nadf, F1[j])
            conf_s = [j for j in prom_idx if conf_j.get(j, 0) >= geracoes_confianca]
            if nadir_uniao and conf_s:
                nadf = np.maximum(nadf, RF[conf_s].max(0))
            escf = np.maximum(nadf - zst, 1e-12)
            dentro = nd[(RF[nd] <= nadf + 1e-9).all(1)]
            anc_d = [int(a) for a in ancoras if (RF[a] <= nadf + 1e-9).all()]
            pool = np.array(list(dict.fromkeys(anc_d + [int(i) for i in dentro])))
            if len(pool) >= N:
                idx = pool[selecao_por_angulo((RF[pool] - zst) / escf, list(range(len(anc_d))), N)]
            else:
                fora_ = np.setdiff1d(nd, pool)
                dfo = np.linalg.norm((RF[fora_] - zst) / escf, axis=1)
                idx = np.concatenate([pool, fora_[np.argsort(dfo)[:N - len(pool)]]])
        else:
            pool = np.array(list(dict.fromkeys([int(a) for a in ancoras] + [int(i) for i in nd])))
            s = selecao_por_angulo((RF[pool] - zst) / esc, list(range(len(ancoras))), N)
            idx = pool[s]
        PX, PF, PCV = RX[idx], RF[idx], RC[idx]
        if callback is not None:
            callback(PX, PF, PCV, frentes_com_restricao(PF, PCV), len(ancoras))

    hist["cantos_promovidos_finais"] = len(prom)
    hist["promovidos_finais_F"] = [f.copy() for (x, f, cv) in prom]
    hist["cantos_X"] = RX[cantos_idx].copy() if ger > 0 else np.zeros((0, D))
    hist["cantos_F"] = RF[cantos_idx].copy() if ger > 0 else np.zeros((0, M))
    return PX, PF, PCV, hist
