import os
import sys

import numpy as np
import moeabench as mb
from moeabench.progress import get_active_pbar

sys.path.append(os.path.abspath("."))
from src.meamt_cantos import executa


def _normalize_constraints(constraints, n_individuals):
    G = np.asarray(constraints, dtype=float)

    if G.size == 0 and n_individuals > 0:
        raise ValueError("G vazio para um lote com indivíduos")
    if G.ndim == 0:
        if n_individuals != 1:
            raise ValueError("G escalar só é válido para um indivíduo")
        G = G.reshape(1, 1)
    elif G.ndim == 1:
        if n_individuals == 1:
            G = G.reshape(1, -1)
        elif G.shape[0] == n_individuals:
            G = G.reshape(n_individuals, 1)
        else:
            raise ValueError(
                f"shape de G incompatível: {G.shape} para {n_individuals} indivíduos"
            )
    elif G.ndim == 2:
        if G.shape[0] == n_individuals:
            pass
        elif n_individuals > 1 and G.shape == (1, n_individuals):
            G = G.T
        else:
            raise ValueError(
                f"shape de G incompatível: {G.shape} para {n_individuals} indivíduos"
            )
    else:
        raise ValueError(f"G deve ter no máximo 2 dimensões; recebido ndim={G.ndim}")

    if not np.all(np.isfinite(G)):
        raise ValueError("G contém valores de restrição não finitos")
    return G


def _normalize_objectives(objectives, n_individuals, n_obj):
    F = np.asarray(objectives, dtype=float)
    if F.ndim == 1 and n_individuals == 1:
        F = F.reshape(1, -1)
    if F.ndim != 2 or F.shape != (n_individuals, n_obj):
        raise ValueError(
            f"shape de F incompatível: {F.shape}; esperado {(n_individuals, n_obj)}"
        )
    if not np.all(np.isfinite(F)):
        raise ValueError("F contém valores de objetivo não finitos")
    return F


def _number_of_constraints(problem):
    for name in ("get_n_ieq_constr", "n_ieq_constr"):
        value = getattr(problem, name, None)
        if value is not None:
            value = value() if callable(value) else value
            return int(value)
    return 0


def _limites(valor, n_var):
    v = np.asarray(valor, dtype=float)
    return np.full(n_var, float(v)) if v.ndim == 0 else v.reshape(n_var)


# ======================================================================
# Configuracao por versoes
# ======================================================================
# Valores padrao de todas as opcoes (os mesmos do nucleo).
PADRAO = dict(
    frac_fase1=0.3, mu_fase1=None, peso_soma=0.01, promocao="mascaras", selecao_pais="aleatoria",
    # --- so no modo "mascaras"
    regra_cantos="mascaras", niveis_mascaras=None, ancora_estavel=0, nadir_por="cantos",
    vagas_lex=False, desempate="soma", tol_empate=0.0,
    elite_k=0, frac_elite=0.0, elite_persistente=False, elite_vagas="todas",
    # --- so no modo "angular"
    tau=10.0, K_promocao=10, atualizacao="dominancia", n_candidatos=1, filtro_canto=None,
    remover_bordas=False, L_remocao=20, regra_promocao="estabilidade", frac_candidato=0.1,
    operador_candidato="cruzamento", eps_soma=0.1, filtro_nadir=False, nadir_uniao=False,
    geracoes_confianca=0, refino_cantos=0.0, refino_decai=False,
)
SO_MASCARAS = {"regra_cantos", "niveis_mascaras", "ancora_estavel", "nadir_por", "vagas_lex", "desempate",
               "tol_empate", "elite_k", "frac_elite", "elite_persistente", "elite_vagas"}
SO_ANGULAR = {"tau", "K_promocao", "atualizacao", "n_candidatos", "filtro_canto", "remover_bordas", "L_remocao",
              "regra_promocao", "frac_candidato", "operador_candidato", "eps_soma", "filtro_nadir", "nadir_uniao",
              "geracoes_confianca", "refino_cantos", "refino_decai"}
VALIDOS = dict(
    promocao={"mascaras", "angular"}, selecao_pais={"aleatoria", "periferia"}, regra_cantos={"mascaras", "maoeacs"},
    nadir_por={"cantos", "nd"}, desempate={"soma", "lexicografico"}, elite_vagas={"todas", "lex"},
    atualizacao={"dominancia", "periferia", "cone_ideal"}, filtro_canto={None, "estrito", "nao_estrito"},
    regra_promocao={"estabilidade", "estagnacao"}, operador_candidato={"cruzamento", "mutacao"},
)
# Versoes prontas: so as opcoes que diferem do padrao.
VERSOES = {
    "mascaras": dict(),
    "mascaras_nd": dict(nadir_por="nd", peso_soma=1e-4),
    "angular_baseline": dict(promocao="angular", peso_soma=1e-4, selecao_pais="periferia"),
    "estagnacao_filtro": dict(promocao="angular", peso_soma=1e-4, regra_promocao="estagnacao",
                              refino_cantos=0.5, filtro_nadir=True),
    "estagnacao_uniao": dict(promocao="angular", peso_soma=1e-4, regra_promocao="estagnacao",
                             refino_cantos=0.5, filtro_nadir=True, nadir_uniao=True, geracoes_confianca=20),
    "estagnacao_sem_filtro": dict(promocao="angular", peso_soma=1e-4, regra_promocao="estagnacao",
                                  refino_cantos=0.5),
}
DESCRICAO_VERSOES = {
    "mascaras": "cantos pelas vagas de todas as mascaras (versao original)",
    "mascaras_nd": "mascaras com nadir pelo nao-dominado e rho = 1e-4",
    "angular_baseline": "promocao angular (estabilidade) + torneio pela periferia",
    "estagnacao_filtro": "promocao por estagnacao + refinamento 50% + filtro do nadir do MaOEA-CS",
    "estagnacao_uniao": "como estagnacao_filtro, com o nadir estendido pelos cantos confiaveis (20 ger.)",
    "estagnacao_sem_filtro": "promocao por estagnacao + refinamento 50%, sem filtro do nadir",
}


def resolve_configuracao(versao=None, base=None, **ajustes):
    """Monta a configuracao final: padrao (ou base) -> versao -> ajustes, e a valida."""
    if versao is not None and versao not in VERSOES:
        raise ValueError("versao desconhecida: %r. Versoes: %s" % (versao, ", ".join(VERSOES)))
    cfg = dict(PADRAO) if (versao is not None or base is None) else dict(base)
    if versao is not None:
        cfg.update(VERSOES[versao])
    desconhecidas = set(ajustes) - set(PADRAO)
    if desconhecidas:
        raise ValueError("opcoes desconhecidas: %s" % ", ".join(sorted(desconhecidas)))
    cfg.update(ajustes)
    for k, validos in VALIDOS.items():
        if cfg[k] not in validos:
            raise ValueError("valor invalido para %s: %r (validos: %s)" % (k, cfg[k], sorted(map(str, validos))))
    import warnings
    ignoradas = SO_ANGULAR if cfg["promocao"] == "mascaras" else SO_MASCARAS
    fora = [k for k in ignoradas if cfg[k] != PADRAO[k]]
    if fora:
        warnings.warn("opcoes ignoradas no modo promocao=%r: %s" % (cfg["promocao"], ", ".join(sorted(fora))))
    return cfg



class MEAMT_CANTOS(mb.moeas.BaseMoea):
    """MEAMT por Cantos: cantos selecionados na população para todas as máscaras
    de objetivos (critérios V0 e V2), protegidos na seleção por ângulo.

    Parâmetros de classe (ajuste por atributo antes de rodar):
      frac_fase1      -- fração do orçamento para o refino das máscaras de nível 1 e m-1
      mu_fase1        -- população de cada máscara na fase 1 (None = N // 2m)
      regra_cantos    -- "mascaras" (proposta) ou "maoeacs" (regra do MaOEA-CS, para comparação)
      niveis_mascaras -- níveis de máscara na fase 2 (None = todos até 10 objetivos)
      ancora_estavel  -- só cantos estáveis por K gerações viram âncoras (0 = todos)
      nadir_por       -- "cantos" ou "nd" (máximo do conjunto não-dominado); "nd"
                         evita descartar as soluções além de cantos que ainda não
                         chegaram às pontas (DPF4, DTLZ9)
      peso_soma       -- peso rho do termo de soma nos critérios V0 e V2
      vagas_lex       -- uma vaga extra por objetivo inativo, com desempate só por ele
                         (alcança cantos que são mínimos lexicográficos, como no DTLZ8)
      desempate       -- "soma" (padrão) ou "lexicografico" (o termo de soma só decide
                         quando o máximo dos ativos empata)
      tol_empate      -- tolerância do empate no modo lexicográfico
      promocao        -- "mascaras" (padrão) ou "angular": cantos-base pelas máscaras de
                         nível 1 e m − 1 e novos cantos promovidos pela soma das
                         distâncias angulares (nadir sempre pelo conjunto não-dominado)
      tau             -- limiar angular em graus (só no modo "angular")
      K_promocao      -- gerações na mesma direção para promover um candidato
      atualizacao     -- "dominancia" (padrão), "periferia" ou "cone_ideal" (só no modo "angular")
      n_candidatos    -- candidatos a canto acompanhados ao mesmo tempo (padrão 1)
      filtro_canto    -- None (padrão), "nao_estrito" ou "estrito": o candidato precisa ter
                         menos direções ocupadas (−fᵢ/+fᵢ) que os 2m vizinhos mais próximos
      remover_bordas, L_remocao
                      -- remove a proteção de cantos promovidos que falham o teste estrito
                         de direções por L_remocao gerações seguidas
      regra_promocao  -- "estabilidade" (padrão) ou "estagnacao": o candidato recebe uma
                         fração dos filhos e só é promovido após K_promocao gerações sem
                         que surja um ponto que o domine ou que esteja mais para fora
      frac_candidato  -- fração dos filhos dada ao candidato (padrão 0,1; regra "estagnacao")
      operador_candidato -- "cruzamento" (padrão) ou "mutacao" (regra "estagnacao")
      eps_soma        -- melhora mínima, em graus, na soma de ângulos (regra "estagnacao")
      filtro_nadir    -- aplica na seleção o filtro do nadir do MaOEA-CS (padrão False)
      nadir_uniao     -- com filtro_nadir: o nadir também é estendido pelos cantos promovidos
      geracoes_confianca -- com nadir_uniao: só promovidos há tantas gerações sem melhora
                         entram no nadir (padrão 0 = todos)
      refino_cantos   -- fração dos filhos gerada por mutação em torno das âncoras (padrão 0)
      refino_decai    -- se True, a fração de refinamento cai linearmente até zero
      selecao_pais    -- "aleatoria" (padrão) ou "periferia": torneio binário pela maior
                         soma das distâncias angulares aos cantos
      elite_k, frac_elite, elite_persistente, elite_vagas
                      -- reprodução dirigida pelas elites das vagas (só no modo "mascaras")
    Orçamento total: population * (generations + 1) avaliações.
    """

    frac_fase1 = 0.3
    mu_fase1 = None
    regra_cantos = "mascaras"
    niveis_mascaras = None
    ancora_estavel = 0
    nadir_por = "cantos"
    peso_soma = 0.01
    vagas_lex = False
    desempate = "soma"
    tol_empate = 0.0
    promocao = "mascaras"
    tau = 10.0
    K_promocao = 10
    atualizacao = "dominancia"
    n_candidatos = 1
    filtro_canto = None
    remover_bordas = False
    L_remocao = 20
    regra_promocao = "estabilidade"
    frac_candidato = 0.1
    operador_candidato = "cruzamento"
    eps_soma = 0.1
    filtro_nadir = False
    nadir_uniao = False
    geracoes_confianca = 0
    refino_cantos = 0.0
    refino_decai = False
    selecao_pais = "aleatoria"
    elite_k = 0
    frac_elite = 0.0
    elite_persistente = False
    elite_vagas = "todas"

    versao = None

    def __init__(self, problem=None, population=None, generations=None, seed=None, versao=None, **ajustes):
        """versao: nome de uma versao pronta (veja MEAMT_CANTOS.versoes()). ajustes:
        opcoes individuais aplicadas por cima da versao, ex.: tau=20.
        Sem versao, vale o comportamento antigo (atributos da classe)."""
        super().__init__(problem, population, generations, seed)
        self.versao_escolhida = versao if versao is not None else type(self).versao
        self.ajustes = ajustes
        self.configuracao()            # valida ja na criacao
        self.name = "MEAMTCANTOS" + ("-" + self.versao_escolhida if self.versao_escolhida else "")

    def configuracao(self):
        """Configuracao efetiva que sera usada nesta execucao."""
        if self.versao_escolhida is not None:
            return resolve_configuracao(self.versao_escolhida, **self.ajustes)
        base = {k: getattr(type(self), k) for k in PADRAO}
        return resolve_configuracao(None, base=base, **self.ajustes)

    @staticmethod
    def versoes():
        for nome, desc in DESCRICAO_VERSOES.items():
            print("%-22s %s" % (nome, desc))

    def evaluation(self):
        # ==========================================
        # 1. CONTRATO DO MOEABENCH: Acesso ao Problema
        # ==========================================
        mop = self.get_problem()
        n_obj = mop.M
        n_var = mop.N
        n_constraints = _number_of_constraints(mop)
        xl = _limites(mop.xl, n_var)
        xu = _limites(mop.xu, n_var)

        self.F_gens = []
        self.X_gens = []
        self.F_nd_gens = []
        self.X_nd_gens = []
        self.F_dom_gens = []
        self.X_dom_gens = []
        self.fes_gasto = 0
        self.info = {}     # no modo "angular", recebe o histórico de promoções

        # ==========================================
        # 2. CONTRATO DO MOEABENCH: Avaliação Oficial
        # ==========================================
        # O núcleo trabalha em [0, 1]^n_var; aqui convertemos para os limites
        # reais do problema antes de avaliar.
        def avaliar(X01):
            X_eval = xl + np.asarray(X01) * (xu - xl)
            n = len(X_eval)

            # A chamada à evaluation_benchmark é OBRIGATÓRIA.
            # Ela processa penalidades, restrições e conta os FES para o framework.
            resultado = self.evaluation_benchmark(X_eval)
            F = _normalize_objectives(resultado["F"], n, n_obj)

            if "G" in resultado:
                G = _normalize_constraints(resultado["G"], n)
                CV = np.maximum(G, 0.0).sum(axis=1)
            elif n_constraints > 0:
                raise ValueError(
                    "problema restrito não retornou G em evaluation_benchmark"
                )
            else:
                CV = np.zeros(n, dtype=float)

            self.fes_gasto += n
            return F, CV

        # ==========================================
        # 3. CALLBACK DE HISTÓRICO (uma chamada por geração)
        # ==========================================
        # rank = 0 é a primeira frente com restrições: não-dominados entre os
        # factíveis (ou os de menor violação, se não houver factível).
        def snapshot_callback(X01, F, CV, rank, n_cantos):
            X = xl + X01 * (xu - xl)
            nd = rank == 0

            self.F_gens.append(np.asarray(F).copy())
            self.X_gens.append(X.copy())
            self.F_nd_gens.append(F[nd].copy())
            self.X_nd_gens.append(X[nd].copy())
            self.F_dom_gens.append(F[~nd].copy())
            self.X_dom_gens.append(X[~nd].copy())

            pbar = get_active_pbar()
            if pbar:
                generation = min(len(self.F_gens) - 1, self.generations)
                pbar.update_to(generation)

        # ==========================================
        # 4. MOTOR EVOLUTIVO
        # ==========================================
        cfg = self.configuracao()
        X01, F, CV = executa(
            avaliar,
            n_obj=n_obj,
            n_var=n_var,
            N=self.population,
            n_ger=self.generations,
            seed=self.seed,
            info=self.info,
            callback=snapshot_callback,
            **cfg,
        )

        # ==========================================
        # 5. FRONTEIRA FINAL: não-dominados da população final
        # ==========================================
        # Mesma regra de restrição do núcleo: se houver factíveis, só eles.
        fac = CV <= 0
        if fac.any():
            Ff = F[fac]
            le = (Ff[:, None, :] <= Ff[None, :, :]).all(2)
            lt = (Ff[:, None, :] < Ff[None, :, :]).any(2)
            F_final = Ff[~(le & lt).any(0)]
        else:
            F_final = F[CV <= CV.min()]

        # ==========================================
        # 6. CONTRATO DO MOEABENCH: Retorno Exato
        # ==========================================
        return (
            self.F_gens,
            self.X_gens,
            F_final,
            self.F_nd_gens,
            self.X_nd_gens,
            self.F_dom_gens,
            self.X_dom_gens,
        )
