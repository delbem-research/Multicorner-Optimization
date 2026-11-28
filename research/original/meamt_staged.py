import math
import random
from itertools import chain
from collections import deque

import numpy as np
from deap import creator, base, tools

# ==========================================
# 1. SETUP DE CLASSES E TOOLBOX
# ==========================================

class ConstraintFitness(base.Fitness):
    """Fitness que aplica constraint-domination sem penalizar objetivos."""

    def __init__(self, values=()):
        super().__init__(values)
        self.constraint_violation = 0.0

    def dominates(self, other, obj=slice(None)):
        self_feasible = self.constraint_violation == 0.0
        other_feasible = other.constraint_violation == 0.0

        if self_feasible and not other_feasible:
            return True
        if not self_feasible and other_feasible:
            return False
        if not self_feasible:
            return self.constraint_violation < other.constraint_violation
        return super().dominates(other, obj)

    def __eq__(self, other):
        if not isinstance(other, base.Fitness):
            return NotImplemented
        return (
            self.wvalues == other.wvalues
            and self.constraint_violation
            == getattr(other, "constraint_violation", 0.0)
        )

    def __hash__(self):
        return hash((self.wvalues, self.constraint_violation))


def setup_deap_classes(n_obj):
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", ConstraintFitness, weights=(-1.0,) * n_obj)
        creator.create("Individual", list, fitness=creator.FitnessMin, Parent_Table=None)
        creator.create("SubPopulation", list, score=0.0)

def build_toolbox(funcao_avaliacao, ind_size, n_pop, n_obj):
    setup_deap_classes(n_obj)
    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=ind_size)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual, n=n_pop)
    toolbox.register("evaluate", funcao_avaliacao) 
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=20.0, low=0.0, up=1.0)
    toolbox.register("mutate", tools.mutPolynomialBounded, eta=20.0, low=0.0, up=1.0, indpb=1.0/ind_size)
    toolbox.register("clone", fast_clone)
    return toolbox

# ==========================================
# 1.5 CACHE DE PERFORMANCE (OTIMIZAÇÃO EXTREMA)
# ==========================================
_INACTIVE_OBJS_CACHE = {}
_ACTIVE_OBJS_CACHE = {}

def fast_clone(ind):
    new_ind = creator.Individual(ind)              # copia os genes (floats, imutáveis)
    if ind.fitness.valid:
        new_ind.fitness.values = ind.fitness.values
    new_ind.fitness.constraint_violation = getattr(
        ind.fitness, "constraint_violation", 0.0
    )
    new_ind.Parent_Table = ind.Parent_Table
    return new_ind

def get_inactive_objs(mask, n_obj):
    """Retorna estritamente os índices que devem ser zerados. Ignora os ativos."""
    key = (mask, n_obj)
    if key not in _INACTIVE_OBJS_CACHE:
        _INACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if not ((mask >> i) & 1)]
    return _INACTIVE_OBJS_CACHE[key]

def get_active_objs(mask, n_obj):
    """Complemento de get_inactive_objs: índices dos objetivos ATIVOS para esta máscara."""
    key = (mask, n_obj)
    if key not in _ACTIVE_OBJS_CACHE:
        inactive = set(get_inactive_objs(mask, n_obj))
        _ACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if i not in inactive]
    return _ACTIVE_OBJS_CACHE[key]

# ==========================================
# CORREÇÃO #1: crowding distance restrita aos objetivos ativos
# ==========================================
def _assign_crowding_dist_active(individuals, active_indices):
    """Igual a tools.emo.assignCrowdingDist, mas considera apenas os
    objetivos em `active_indices` no cálculo da distância."""
    if len(individuals) == 0:
        return

    distances = [0.0] * len(individuals)
    crowd = [(ind.fitness.values, i) for i, ind in enumerate(individuals)]
    n_active = len(active_indices)

    if n_active == 0:
        for i in range(len(individuals)):
            individuals[i].fitness.crowding_dist = 0.0
        return

    for i in active_indices:
        crowd.sort(key=lambda element: element[0][i])
        distances[crowd[0][1]] = float("inf")
        distances[crowd[-1][1]] = float("inf")
        if crowd[-1][0][i] == crowd[0][0][i]:
            continue
        norm = n_active * float(crowd[-1][0][i] - crowd[0][0][i])
        for prev, cur, nxt in zip(crowd[:-2], crowd[1:-1], crowd[2:]):
            distances[cur[1]] += (nxt[0][i] - prev[0][i]) / norm

    for i, dist in enumerate(distances):
        individuals[i].fitness.crowding_dist = dist

def _sel_nsga2_active_desempate(individuals, k, active_indices, all_indices):
    """MELHORIA 2: igual a _sel_nsga2_active, mas quando há EMPATE no
    crowding distance dentro da última frente (o que acontece assim que
    muitos indivíduos zeram o objetivo ativo, ou quando a máscara tem
    poucos objetivos e a distância vira degenerada), desempata pela soma
    dos objetivos INATIVOS -- em vez de deixar a escolha à deriva.

    Motivação: no DTLZ3 medimos tabelas de 1 objetivo que zeravam f
    perfeitamente e mesmo assim ficavam com g≈900, porque nada no
    critério local discriminava entre elas depois do empate. Isso cria
    pressão indireta sobre a parte do problema que a máscara ignora, sem
    deixar de priorizar o objetivo ativo (o desempate só age DEPOIS da
    dominância e do crowding)."""
    fronts = tools.sortNondominated(individuals, k)
    for front in fronts:
        _assign_crowding_dist_active(front, active_indices)

    inativos = [i for i in all_indices if i not in set(active_indices)]

    chosen = list(chain(*fronts[:-1]))
    k = k - len(chosen)
    if k > 0:
        if inativos:
            # Ordena por crowding distance EXATAMENTE como o NSGA-II faz
            # (reverse=True sobre o cd), e só usa a soma dos objetivos
            # inativos pra desempatar valores de cd IDÊNTICOS -- arredondar
            # é necessário porque cd são floats contínuos que quase nunca
            # empatam exatamente, e sem isso o segundo critério nunca agiria
            # (ou, pior, mudaria a ordenação primária).
            def chave(ind):
                cd = ind.fitness.crowding_dist
                cd_key = float('inf') if cd == float('inf') else round(cd, 9)
                soma_inat = sum(ind.fitness.values[i] for i in inativos)
                return (cd_key, -soma_inat)
            sorted_front = sorted(fronts[-1], key=chave, reverse=True)
        else:
            sorted_front = sorted(fronts[-1], key=lambda ind: ind.fitness.crowding_dist, reverse=True)
        chosen.extend(sorted_front[:k])

    return chosen

def sel_nsga2_desempate(offspring, mask, max_table_size, nobj):
    """Seleção mascarada com desempate por objetivos inativos (MELHORIA 2).
    Drop-in replacement de sel_nsga2."""
    if len(offspring) < max_table_size:
        return creator.SubPopulation(offspring)
    active_indices = get_active_objs(mask, nobj)
    if not active_indices:
        return creator.SubPopulation(offspring[:max_table_size])
    survivors = _sel_nsga2_active_desempate(offspring, max_table_size, active_indices, list(range(nobj)))
    return creator.SubPopulation(survivors)

def detectar_tabelas_norma_alta(tables, masks, n_obj, limiar_norma=1.5, modo="relativo", fator=3.0):
    """MELHORIA 1 (corrigida): detecta tabelas presas pela NORMA do vetor
    de objetivos (que em DTLZ2/3/4 vale exatamente 1+g).

    ATENÇÃO ao modo: com limiar ABSOLUTO, no início da execução TODAS as
    tabelas têm norma ~1000 (população aleatória tem g enorme), então o
    critério marca todas e a reinicialização dispara sem parar, impedindo
    qualquer convergência -- foi exatamente o que aconteceu no primeiro
    teste (IGD 2,58 vs 0,23 do baseline).

    modo="relativo" (default): marca só as tabelas cuja norma está `fator`
    vezes acima da MEDIANA das tabelas -- identifica quem ficou pra trás
    em relação ao resto, em qualquer fase da execução.
    modo="absoluto": comportamento antigo, só deve ser usado quando já se
    espera convergência (fase final)."""
    normas = {}
    for mask in masks:
        tbl = tables.get(mask)
        if not tbl or len(tbl) == 0:
            continue
        ns = [math.sqrt(sum(v * v for v in ind.fitness.values)) for ind in tbl]
        normas[mask] = sum(ns) / len(ns)

    if not normas:
        return []

    if modo == "absoluto":
        return [m for m, v in normas.items() if v > limiar_norma]

    vals = sorted(normas.values())
    mediana = vals[len(vals) // 2]
    corte = max(limiar_norma, mediana * fator)
    return [m for m, v in normas.items() if v > corte]

def _sel_nsga2_active(individuals, k, active_indices):
    """Igual a tools.selNSGA2, mas usa _assign_crowding_dist_active em vez
    da assignCrowdingDist padrão do DEAP (que olha todos os objetivos)."""
    fronts = tools.sortNondominated(individuals, k)
    for front in fronts:
        _assign_crowding_dist_active(front, active_indices)

    chosen = list(chain(*fronts[:-1]))
    k = k - len(chosen)
    if k > 0:
        sorted_front = sorted(fronts[-1], key=lambda ind: ind.fitness.crowding_dist, reverse=True)
        chosen.extend(sorted_front[:k])

    return chosen

# ==========================================
# 2. OPERADORES PRINCIPAIS DO MEAMT
# ==========================================
def gen_inicial_tables(pop_ini, num_tables, table_size, n_obj):
    tables = dict()
    for i in range(1, num_tables):
        tables[i] = sel_nsga2(pop_ini, i, table_size[i], n_obj) 
    return tables

# ==========================================
# MUDANÇA ARQUITETURAL: OTIMIZAÇÃO EM ESTÁGIOS POR NÍVEL
# ==========================================
# Em vez de rodar todas as 2^n_obj-1 tabelas simultaneamente do início ao
# fim, agrupamos as tabelas por NÍVEL = número de objetivos ativos na
# máscara (popcount). Nível 1 = tabelas de 1 objetivo (n_obj delas),
# nível 2 = tabelas de 2 objetivos (C(n_obj,2) delas), ..., nível n_obj =
# só a tabela com todos os objetivos ativos.
#
# Cada nível roda por um número FIXO de gerações (orçamento total dividido
# igualmente entre os n_obj níveis). Ao final de um nível, a população de
# cada tabela do PRÓXIMO nível é semeada pela união (sem duplicar por id)
# das populações finais de todas as suas tabelas "subconjunto" no nível
# anterior (ex.: tabela {1,2,3} é semeada por {1,2}, {1,3} e {2,3}).
#
# O arquivo externo (equivalente à antiga Tabela 0) É COMPARTILHADO e
# persiste por TODOS os níveis -- nunca é reiniciado entre eles.
#
# Isso NÃO reduz o número total de tabelas (a soma de C(n,k) para todo k
# ainda é 2^n_obj-1) -- só muda quando cada uma é processada, e em qual
# momento o orçamento é gasto nela. O ganho esperado é de eficiência
# (warm start), não de escala combinatória.
# ==========================================

def popcount(m):
    return bin(m).count("1")

def masks_by_level(n_obj):
    """Retorna {nivel: [lista de máscaras com esse popcount]}, nivel de 1 a n_obj."""
    niveis = {}
    for m in range(1, 2 ** n_obj):
        k = popcount(m)
        niveis.setdefault(k, []).append(m)
    return niveis

def select_parents_niveis(tables, masks_ativos):
    """Igual a select_parents, mas sorteia entre as máscaras ATIVAS neste
    nível (não precisa ser um intervalo contíguo 1..num_tables-1)."""
    selected = []
    for _ in range(2):
        m1 = random.choice(masks_ativos)
        m2 = random.choice(masks_ativos)

        if len(tables[m1]) == 0: winner = m2
        elif len(tables[m2]) == 0: winner = m1
        elif tables[m1].score >= tables[m2].score:
            winner = m1
        else:
            winner = m2

        ind = random.choice(tables[winner])
        selected.append((ind, winner))

    return selected

# ==========================================
# PRESSÃO SELETIVA DENTRO DA TABELA: torneio binário em vez de random.choice
# ==========================================
def _dominates_active_constrained(fit_a, fit_b, active_indices):
    """Dominância restrita aos objetivos ativos da tabela, respeitando
    factibilidade primeiro (constraint-domination) -- importante em
    problemas restritos como o DTLZ9."""
    cv_a = getattr(fit_a, 'constraint_violation', 0.0)
    cv_b = getattr(fit_b, 'constraint_violation', 0.0)
    a_feasible = cv_a == 0.0
    b_feasible = cv_b == 0.0
    if a_feasible and not b_feasible:
        return True
    if not a_feasible and b_feasible:
        return False
    if not a_feasible:
        return cv_a < cv_b

    not_worse = True
    strictly_better = False
    for i in active_indices:
        if fit_a.values[i] > fit_b.values[i]:
            not_worse = False
            break
        elif fit_a.values[i] < fit_b.values[i]:
            strictly_better = True
    return not_worse and strictly_better

def _tournament_pick(table, mask, n_obj):
    """Sorteia 2 indivíduos da tabela vencedora e fica com o que domina o
    outro (factibilidade primeiro, depois objetivos ativos da máscara);
    empate desempatado por crowding distance. Em vez de random.choice
    (zero pressão seletiva dentro da tabela)."""
    if len(table) == 1:
        return table[0]
    a, b = random.sample(table, 2)
    active = get_active_objs(mask, n_obj)
    if _dominates_active_constrained(a.fitness, b.fitness, active):
        return a
    if _dominates_active_constrained(b.fitness, a.fitness, active):
        return b
    cd_a = getattr(a.fitness, 'crowding_dist', 0.0)
    cd_b = getattr(b.fitness, 'crowding_dist', 0.0)
    return a if cd_a >= cd_b else b

def select_parents_niveis_torneio(tables, masks_ativos, n_obj):
    """Igual a select_parents_niveis, mas usa _tournament_pick em vez de
    random.choice pra escolher o indivíduo dentro da tabela vencedora."""
    selected = []
    for _ in range(2):
        m1 = random.choice(masks_ativos)
        m2 = random.choice(masks_ativos)

        if len(tables[m1]) == 0: winner = m2
        elif len(tables[m2]) == 0: winner = m1
        elif tables[m1].score >= tables[m2].score:
            winner = m1
        else:
            winner = m2

        ind = _tournament_pick(tables[winner], winner, n_obj)
        selected.append((ind, winner))

    return selected

def insert_in_tables_niveis(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None):
    """Igual a insert_in_tables, mas iterando só sobre as máscaras ativas
    deste nível em vez de range(1, num_tables). Se `lineage_log` (lista)
    for passado, registra por geração {"mesma_tabela": X, "tabela_diferente": Y}
    contando, entre os sobreviventes desta geração, quantos têm
    Parent_Table igual à tabela onde sobreviveram (auto-reprodução) vs
    diferente (colaboração real entre tabelas)."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    for mask in masks_ativos:
        for ind in tables[mask]:
            if id(ind) in offspring_ids:
                parent_mask = getattr(ind, 'Parent_Table', None)
                if parent_mask is not None and parent_mask in tables:
                    tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    min_vagas = 3

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} pequeno demais pra manter "
              f"min_vagas={min_vagas} nas {num_subtables} tabelas deste nível. "
              f"Usando piso efetivo {effective_min_vagas}.")

    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    total_delta = sum(deltas)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = effective_min_vagas + extras[idx]

def diversidade_tabela(tbl, mask, n_obj):
    """Desvio padrão médio dos valores nos objetivos ATIVOS da tabela.
    Cai perto de zero quando os membros colapsaram em pontos quase
    idênticos (o problema que identificamos na Tabela 7 do DTLZ5)."""
    if len(tbl) <= 1:
        return 0.0
    active = get_active_objs(mask, n_obj)
    if not active:
        return 0.0
    stds = []
    for i in active:
        vals = [ind.fitness.values[i] for ind in tbl]
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        stds.append(var ** 0.5)
    return sum(stds) / len(stds)

# ==========================================
# VARIANTE B: peso de alocação multiplicado pela diversidade normalizada
# ==========================================
def insert_in_tables_niveis_diversidade(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None):
    """Igual a insert_in_tables_niveis, mas o peso de alocação (derivada)
    de cada tabela é multiplicado por sua diversidade normalizada (0 a 1,
    relativa à tabela mais diversa da fase). Uma tabela colapsada some do
    numerador da alocação mesmo com score/derivada alta -- o crescimento
    dela trava perto do piso."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    for mask in masks_ativos:
        for ind in tables[mask]:
            if id(ind) in offspring_ids:
                parent_mask = getattr(ind, 'Parent_Table', None)
                if parent_mask is not None and parent_mask in tables:
                    tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    min_vagas = 3

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} pequeno demais pra manter "
              f"min_vagas={min_vagas} nas {num_subtables} tabelas deste nível. "
              f"Usando piso efetivo {effective_min_vagas}.")

    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    diversidades = [diversidade_tabela(tables[m], m, n_obj) for m in masks_ativos]
    max_div = max(diversidades) if diversidades else 0.0
    if max_div > 0:
        fatores_div = [max(0.01, d / max_div) for d in diversidades]
    else:
        fatores_div = [1.0] * len(masks_ativos)
    deltas = [max(0.01, deltas[idx] * fatores_div[idx]) for idx in range(len(masks_ativos))]

    total_delta = sum(deltas)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = effective_min_vagas + extras[idx]

# ==========================================
# VARIANTE C: corte direto pro piso quando diversidade < limiar
# ==========================================
def insert_in_tables_niveis_corte(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None, limiar_diversidade=1e-6):
    """Igual a insert_in_tables_niveis, mas qualquer tabela com diversidade
    abaixo de `limiar_diversidade` (essencialmente pontos idênticos, ruído
    de ponto flutuante) tem peso de alocação ZERADO -- trava exatamente no
    piso, não importa o score/derivada dela."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    for mask in masks_ativos:
        for ind in tables[mask]:
            if id(ind) in offspring_ids:
                parent_mask = getattr(ind, 'Parent_Table', None)
                if parent_mask is not None and parent_mask in tables:
                    tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    min_vagas = 3

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} pequeno demais pra manter "
              f"min_vagas={min_vagas} nas {num_subtables} tabelas deste nível. "
              f"Usando piso efetivo {effective_min_vagas}.")

    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    diversidades = [diversidade_tabela(tables[m], m, n_obj) for m in masks_ativos]
    deltas = [deltas[idx] if diversidades[idx] >= limiar_diversidade else 0.0 for idx in range(len(masks_ativos))]

    total_delta = sum(deltas)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = effective_min_vagas + extras[idx]

def seed_next_level(tables_nivel_anterior, masks_novo_nivel, table_size, n_obj):
    """Semeia cada tabela do novo nível com a união (sem duplicar por id)
    das populações finais de todas as suas tabelas subconjunto no nível
    anterior, depois roda sel_nsga2 pra reduzir ao tamanho alvo."""
    novas = {}
    for mask in masks_novo_nivel:
        subset_masks = []
        for bit in range(n_obj):
            if (mask >> bit) & 1:
                sub = mask & ~(1 << bit)
                if sub != 0 and sub in tables_nivel_anterior:
                    subset_masks.append(sub)

        candidatos = {}
        for sub in subset_masks:
            for ind in tables_nivel_anterior[sub]:
                candidatos[id(ind)] = ind
        candidatos_list = list(candidatos.values())

        novas[mask] = sel_nsga2(candidatos_list, mask, table_size, n_obj)
    return novas

def run_nivel(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
              toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None):
    """Roda um único nível (fase) por ngen_nivel gerações. archive_holder é
    uma lista de 1 elemento contendo o SubPopulation do arquivo global --
    usado como referência mutável pra persistir entre chamadas (níveis)."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0

    clone = toolbox.clone
    mate = toolbox.mate
    mutate = toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis(tables, masks_ativos)

            off1 = clone(parents[0][0])
            off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]
            off2.Parent_Table = parents[1][1]

            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1)
                del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2)
                del off2.fitness.values

            offspring.append(off1)
            offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        archive.extend([clone(ind) for ind in offspring])
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                truncated = tools.selNSGA2(non_dominated, pop_size)
                archive = creator.SubPopulation(truncated)
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        insert_in_tables_niveis(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_staged(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None):
    """Orquestrador: roda os n_obj níveis em sequência, com orçamento fixo
    (total_gens // n_obj gerações por nível) e semeadura entre níveis.
    Retorna um dict `tables` com a tabela 0 = arquivo global e as tabelas
    do ÚLTIMO nível processado (a de todos os objetivos ativos, sozinha)."""
    niveis = masks_by_level(n_obj)
    gens_por_nivel = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]
    historico_scores = {}

    # --- Nível 1: semeado da população inicial aleatória ---
    masks_nivel = niveis[1]
    base_size = max(3, pop_size // len(masks_nivel))
    tables = {}
    max_table_size = {}
    for mask in masks_nivel:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size

    tables = run_nivel(tables, archive_holder, masks_nivel, pop_size, gens_por_nivel, max_table_size,
                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback)

    # --- Níveis 2..n_obj: semeados pelo nível anterior ---
    for nivel_atual in range(2, n_obj + 1):
        masks_nivel = niveis[nivel_atual]
        base_size = max(3, pop_size // len(masks_nivel))
        max_table_size = {mask: base_size for mask in masks_nivel}
        historico_scores = {}  # nova janela pro novo conjunto de tabelas

        novas_tables = seed_next_level(tables, masks_nivel, base_size, n_obj)
        tables = run_nivel(novas_tables, archive_holder, masks_nivel, pop_size, gens_por_nivel, max_table_size,
                            toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback)

    tables[0] = archive_holder[0]
    return tables

def run_staged_pairs(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """Variante com JANELA DE 2 NÍVEIS ADJACENTES por fase: (1,2) -> (2,3)
    -> (3,4) -> ... -> (n_obj-1, n_obj). O nível mais "velho" da fase
    anterior sai, o nível do meio continua evoluindo sem reseed, e o nível
    novo entra semeado pelo nível anterior (igual ao run_staged, só que
    agora sempre com 2 níveis competindo entre si ao mesmo tempo em vez
    de 1). Se `lineage_log` (lista) for passado, é preenchido por
    insert_in_tables_niveis com estatísticas de auto-reprodução vs
    colaboração cruzada entre tabelas, geração a geração."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]

    # --- Fase 1: níveis 1 e 2 juntos, ambos semeados da população inicial ---
    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    # --- Fases seguintes: (2,3), (3,4), ..., (n_obj-1, n_obj) ---
    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]
        masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo

        base_size = max(3, pop_size // len(active_masks))

        # o nível "velho" desta fase (já ativo na fase anterior) CONTINUA
        # evoluindo sem reseed -- só o nível novo é semeado
        tables_continuadas = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)

        tables = {**tables_continuadas, **tables_novas}
        max_table_size = {mask: base_size for mask in active_masks}
        historico_scores = {}

        tables = run_nivel(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                            toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

def insert_in_tables_niveis_arquivo(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None, ids_creditados=None):
    """Igual a insert_in_tables_niveis, mas a premiação de score NÃO é
    "sobreviveu em alguma tabela" -- é "o clone deste filho sobreviveu no
    ARQUIVO GLOBAL desta geração" (ids_creditados, calculado em
    run_nivel_arquivo). Alinha o incentivo de score com contribuição real
    pro resultado final, em vez de sobrevivência local (que pode ser só
    ruído numérico entre pontos quase idênticos)."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    if ids_creditados is None:
        ids_creditados = set()
    for off in offspring:
        if id(off) in ids_creditados:
            parent_mask = getattr(off, 'Parent_Table', None)
            if parent_mask is not None and parent_mask in tables:
                tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    min_vagas = 3

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} pequeno demais pra manter "
              f"min_vagas={min_vagas} nas {num_subtables} tabelas deste nível. "
              f"Usando piso efetivo {effective_min_vagas}.")

    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    total_delta = sum(deltas)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = effective_min_vagas + extras[idx]

def insert_in_tables_niveis_arquivo_absoluto(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None, ids_creditados=None):
    """Igual a insert_in_tables_niveis_arquivo (mesma premiação por
    contribuição ao arquivo), mas a ALOCAÇÃO usa a regra de três original:
    peso proporcional ao SCORE ABSOLUTO acumulado, sem derivada/sliding
    window. Isola o efeito da derivada mantendo tudo o resto igual."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    if ids_creditados is None:
        ids_creditados = set()
    for off in offspring:
        if id(off) in ids_creditados:
            parent_mask = getattr(off, 'Parent_Table', None)
            if parent_mask is not None and parent_mask in tables:
                tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    min_vagas = 3

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} pequeno demais pra manter "
              f"min_vagas={min_vagas} nas {num_subtables} tabelas deste nível. "
              f"Usando piso efetivo {effective_min_vagas}.")

    # REGRA DE TRÊS: peso = score absoluto (com piso 0.01), sem derivada
    scores = [max(0.01, tables[m].score) for m in masks_ativos]
    total_score = sum(scores)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_score > 0:
        proporcoes = [s / total_score for s in scores]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = effective_min_vagas + extras[idx]

def run_nivel_arquivo_absoluto_torneio(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None):
    """Igual a run_nivel_arquivo_torneio, mas usando alocação por score
    absoluto (insert_in_tables_niveis_arquivo_absoluto) em vez de derivada."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks_ativos, n_obj)
            off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]; off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1); del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2); del off2.fitness.values
            offspring.append(off1); offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())
        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}
        ids_creditados = {oid for oid, cid in offspring_to_clone_id.items() if cid in ids_sobreviventes_arquivo}

        insert_in_tables_niveis_arquivo_absoluto(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, ids_creditados)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_staged_pairs_arquivo_absoluto_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """COM ESTÁGIOS + Variante A (arquivo) + torneio + ALOCAÇÃO POR SCORE
    ABSOLUTO (regra de três, sem derivada) -- isola o efeito da derivada
    contra run_staged_pairs_arquivo_torneio (que usa derivada)."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]
    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}

    tables = run_nivel_arquivo_absoluto_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                                 toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]; masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo
        base_size = max(3, pop_size // len(active_masks))
        tables_cont = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)
        tables = {**tables_cont, **tables_novas}
        max_table_size = {m: base_size for m in active_masks}
        historico_scores = {}
        tables = run_nivel_arquivo_absoluto_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                                     toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

def run_nivel_arquivo(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                       toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None):
    """Igual a run_nivel, mas calcula quais filhos desta geração tiveram um
    clone sobrevivendo no arquivo global (ANTES do truncamento), e credita
    o score só pra esses -- ver insert_in_tables_niveis_arquivo."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0

    clone = toolbox.clone
    mate = toolbox.mate
    mutate = toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis(tables, masks_ativos)

            off1 = clone(parents[0][0])
            off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]
            off2.Parent_Table = parents[1][1]

            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1)
                del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2)
                del off2.fitness.values

            offspring.append(off1)
            offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())

        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                truncated = tools.selNSGA2(non_dominated, pop_size)
                archive = creator.SubPopulation(truncated)
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}
        ids_creditados = {off_id for off_id, clone_id in offspring_to_clone_id.items() if clone_id in ids_sobreviventes_arquivo}

        insert_in_tables_niveis_arquivo(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, ids_creditados)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def insert_tabelas_sem_recompensa(tables, masks_ativos, offspring, max_table_size, n_obj):
    """Só a etapa de inserção/truncamento por tabela (sem calcular nem
    aplicar nenhuma recompensa de score) -- usada pela versão de crédito
    duplo, que calcula a recompensa separadamente antes de chamar isso."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score
    for off in offspring:
        off.Parent_Table = None

def alocar_por_derivada(tables, masks_ativos, max_table_size, n_obj, historico_scores, janela=10, pisos=None):
    """Só a etapa de alocação por derivada (igual ao final de
    insert_in_tables_niveis_arquivo), separada pra reuso. `pisos` opcional
    (dict mask->piso) permite piso por tabela em vez de um valor único."""
    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)

    if pisos is None:
        pisos_efetivos = {m: 3 for m in masks_ativos}
    else:
        pisos_efetivos = dict(pisos)
    piso_total = sum(pisos_efetivos[m] for m in masks_ativos)
    if pop_total < piso_total:
        fator = pop_total / piso_total if piso_total > 0 else 0
        pisos_efetivos = {m: max(1, int(pisos_efetivos[m] * fator)) for m in masks_ativos}
        piso_total = sum(pisos_efetivos.values())

    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    total_delta = sum(deltas)
    vagas_restantes = pop_total - piso_total
    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem = sorted(range(num_subtables), key=lambda i: extras_exatos[i]-extras[i], reverse=True)
        for i in ordem[:falta]:
            extras[i] += 1
    else:
        extras = [0]*num_subtables
    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = pisos_efetivos[mask] + extras[idx]

def run_nivel_arquivo_credito_duplo_torneio(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                                             toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None, pisos=None):
    """Igual a run_nivel_arquivo_torneio, mas credita AS DUAS tabelas-mãe
    de um cruzamento sempre que QUALQUER UM dos dois filhos sobrevive no
    arquivo -- não só a tabela marcada no filho específico que sobreviveu.
    Corrige o viés contra tabelas que são boas PARCEIRAS de cruzamento mas
    raramente "vencem" o sorteio de qual filho fica marcado com qual pai."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        pares_masks = []  # (mask_pai1, mask_pai2) por par de filhos (off1,off2)
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks_ativos, n_obj)
            off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]; off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1); del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2); del off2.fitness.values
            offspring.append(off1); offspring.append(off2)
            pares_masks.append((parents[0][1], parents[1][1]))

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())
        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive
        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}

        # credito duplo: para cada par (off1,off2) gerado do mesmo cruzamento,
        # se QUALQUER UM dos dois clones sobreviveu no arquivo, credita as
        # DUAS mascaras-pai (parents[0][1] e parents[1][1]) daquele par
        if lineage_log is not None:
            mesma, diferente = 0, 0

        for idx in range(0, len(offspring), 2):
            off1, off2 = offspring[idx], offspring[idx + 1]
            m1, m2 = pares_masks[idx // 2]
            sobreviveu = (offspring_to_clone_id[id(off1)] in ids_sobreviventes_arquivo or
                          offspring_to_clone_id[id(off2)] in ids_sobreviventes_arquivo)
            if sobreviveu:
                if m1 in tables:
                    tables[m1].score += 1.0
                if m2 in tables:
                    tables[m2].score += 1.0

        for off in offspring:
            off.Parent_Table = None

        insert_tabelas_sem_recompensa(tables, masks_ativos, offspring, max_table_size, n_obj)
        alocar_por_derivada(tables, masks_ativos, max_table_size, n_obj, historico_scores, janela, pisos)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_flat_arquivo_credito_duplo_piso_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None, piso_nivel1=10, piso_outros=3):
    """SEM ESTÁGIOS + CRÉDITO DUPLO + piso maior pro nível 1 -- combina as
    duas correções testadas separadamente."""
    num_tables = 2 ** n_obj
    active_masks = list(range(1, num_tables))
    pisos = {m: (piso_nivel1 if popcount(m) == 1 else piso_outros) for m in active_masks}

    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}
    archive_holder = [creator.SubPopulation()]

    tables = run_nivel_arquivo_credito_duplo_torneio(tables, archive_holder, active_masks, pop_size, total_gens, max_table_size,
                                                       toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log, pisos)
    tables[0] = archive_holder[0]
    return tables

def run_flat_arquivo_credito_duplo_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """SEM ESTÁGIOS + crédito duplo (às duas tabelas-mãe) + torneio, com
    piso UNIFORME (3) -- testa se o crédito duplo, sozinho, já resolve o
    viés contra o nível 1 sem precisar de piso artificial maior."""
    num_tables = 2 ** n_obj
    active_masks = list(range(1, num_tables))
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}
    archive_holder = [creator.SubPopulation()]

    tables = run_nivel_arquivo_credito_duplo_torneio(tables, archive_holder, active_masks, pop_size, total_gens, max_table_size,
                                                       toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)
    tables[0] = archive_holder[0]
    return tables

def run_nivel_arquivo_torneio(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                               toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None):
    """Igual a run_nivel_arquivo, mas usa select_parents_niveis_torneio em
    vez de select_parents_niveis (Variante A + torneio combinados)."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks_ativos, n_obj)
            off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]; off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1); del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2); del off2.fitness.values
            offspring.append(off1); offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())
        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}
        ids_creditados = {oid for oid, cid in offspring_to_clone_id.items() if cid in ids_sobreviventes_arquivo}

        insert_in_tables_niveis_arquivo(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, ids_creditados)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_nivel_congelado_torneio(tables, archive_holder, masks_evoluindo, masks_congeladas, pop_size, ngen_nivel, max_table_size,
                                 toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None):
    """Roda uma fase onde SÓ `masks_evoluindo` recebe filhos e disputa
    população, mas `masks_congeladas` (níveis já otimizados em fases
    anteriores) continuam disponíveis como PAIS no torneio -- fornecendo
    material genético sem consumir orçamento de população.

    Diferente de run_nivel_arquivo_torneio, onde toda máscara ativa tanto
    gera quanto recebe. Aqui a separação é explícita:
      - seleção de pais: masks_evoluindo + masks_congeladas
      - inserção/alocação: só masks_evoluindo
    O score das congeladas ainda é creditado (elas participam de
    cruzamentos que dão certo), mas não é usado pra alocar população --
    elas mantêm o tamanho que tinham ao congelar."""
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    masks_para_pais = list(masks_evoluindo) + list(masks_congeladas)

    while fes_count < max_fes_nivel:
        for mask in masks_evoluindo:
            print(f"  [Nível {popcount(mask)} ATIVO] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho: {max_table_size[mask]}")
        for mask in masks_congeladas:
            print(f"  [Nível {popcount(mask)} congelado] Tabela {mask} -> n={len(tables[mask])}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks_para_pais, n_obj)
            off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]; off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1); del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2); del off2.fitness.values
            offspring.append(off1); offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())
        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}
        ids_creditados = {oid for oid, cid in offspring_to_clone_id.items() if cid in ids_sobreviventes_arquivo}

        # inserção/alocação SÓ nas máscaras que estão evoluindo nesta fase
        insert_in_tables_niveis_arquivo(tables, masks_evoluindo, offspring, max_table_size, n_obj,
                                         historico_scores, janela, lineage_log, ids_creditados)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_staged_congelado_hibrido_prop(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                                       snapshot_callback=None, lineage_log=None, frac_descongelada=0.4,
                                       modo_orcamento="n_tabelas"):
    """Como run_staged_congelado_hibrido, mas o orçamento da etapa
    congelada é distribuído de forma PROPORCIONAL entre os níveis, em vez
    de igual. Níveis com mais tabelas (ou mais objetivos ativos, que são
    mais difíceis de otimizar) recebem mais gerações.

    modo_orcamento:
      "n_tabelas" -> peso = número de tabelas do nível (C(n,k))
      "nivel"     -> peso = índice do nível (1, 2, 3, ...), favorece
                     fortemente os níveis com mais objetivos
      "misto"     -> peso = n_tabelas * nivel
    """
    niveis = masks_by_level(n_obj)
    gens_final = max(1, int(total_gens * frac_descongelada))
    gens_congeladas = total_gens - gens_final

    if modo_orcamento == "n_tabelas":
        pesos = {lv: len(niveis[lv]) for lv in range(1, n_obj + 1)}
    elif modo_orcamento == "nivel":
        pesos = {lv: lv for lv in range(1, n_obj + 1)}
    elif modo_orcamento == "nivel_inverso":
        # peso maior pros niveis BAIXOS (poucos objetivos): sao os que
        # produzem os especialistas uteis (ex.: tabela 8 do DTLZ9), enquanto
        # os niveis altos travam mesmo com muito tempo
        pesos = {lv: (n_obj - lv + 1) for lv in range(1, n_obj + 1)}
    else:  # misto
        pesos = {lv: len(niveis[lv]) * lv for lv in range(1, n_obj + 1)}

    total_peso = sum(pesos.values())
    gens_por_nivel = {}
    alocado = 0
    for lv in range(1, n_obj):
        g = max(1, int(gens_congeladas * pesos[lv] / total_peso))
        gens_por_nivel[lv] = g
        alocado += g
    gens_por_nivel[n_obj] = max(1, gens_congeladas - alocado)  # resto pro último

    print(f"  [orçamento congelado] {gens_por_nivel} (total={sum(gens_por_nivel.values())}), fase final={gens_final}")

    archive_holder = [creator.SubPopulation()]
    tables = {}
    max_table_size = {}
    masks_congeladas = []

    for nivel in range(1, n_obj + 1):
        masks_nivel = niveis[nivel]
        base_size = max(3, pop_size // len(masks_nivel))
        if nivel == 1:
            for mask in masks_nivel:
                tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
                max_table_size[mask] = base_size
        else:
            tables.update(seed_next_level(tables, masks_nivel, base_size, n_obj))
            for mask in masks_nivel:
                max_table_size[mask] = base_size

        historico_scores = {}
        tables = run_nivel_congelado_torneio(
            tables, archive_holder, masks_nivel, masks_congeladas, pop_size, gens_por_nivel[nivel],
            max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores, janela,
            snapshot_callback, lineage_log
        )
        masks_congeladas = masks_congeladas + list(masks_nivel)

    todas_masks = list(range(1, 2 ** n_obj))
    base_size = max(3, pop_size // len(todas_masks))
    for mask in todas_masks:
        if mask not in tables:
            tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel_arquivo_torneio(
        tables, archive_holder, todas_masks, pop_size, gens_final, max_table_size,
        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log
    )

    tables[0] = archive_holder[0]
    return tables

def evoluir_tabela_isolada(pop_ini, mask, n_obj, table_size, ngen, toolbox, cxpb, mutpb):
    """Evolui UMA tabela completamente sozinha: só ela gera filhos, só ela
    recebe filhos, nenhum cruzamento com outras tabelas. Usa torneio
    interno (_tournament_pick) pra manter a mesma pressão seletiva local
    das outras versões. Retorna a população final da tabela."""
    pop = list(sel_nsga2(pop_ini, mask, table_size, n_obj))
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    max_fes = table_size * ngen
    fes = 0
    while fes < max_fes:
        offspring = []
        while len(offspring) < table_size:
            i1 = _tournament_pick(pop, mask, n_obj)
            i2 = _tournament_pick(pop, mask, n_obj)
            o1, o2 = clone(i1), clone(i2)
            if random.random() < cxpb:
                mate(o1, o2)
                del o1.fitness.values, o2.fitness.values
            if random.random() < mutpb:
                mutate(o1); del o1.fitness.values
            if random.random() < mutpb:
                mutate(o2); del o2.fitness.values
            offspring.append(o1); offspring.append(o2)

        invalid = [i for i in offspring if not i.fitness.valid]
        if invalid:
            if fes + len(invalid) > max_fes:
                invalid = invalid[:(max_fes - fes)]
                offspring = [i for i in offspring if i.fitness.valid] + invalid
            for ind, fit in zip(invalid, toolbox.map(toolbox.evaluate, invalid)):
                ind.fitness.values = fit
            fes += len(invalid)

        pop = list(sel_nsga2(pop + offspring, mask, table_size, n_obj))

    return pop

def run_cantos_isolados(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                         snapshot_callback=None, lineage_log=None, frac_final=0.4):
    """ESTRATÉGIA 1 (sugestão do professor): explorar todos os "cantos"
    isoladamente e só depois juntar tudo numa rodada única do MEAMT.

    Etapa 1: cada uma das 2^n_obj-1 tabelas evolui COMPLETAMENTE SOZINHA,
    sem nenhum cruzamento com as outras -- cada canto do espaço de
    objetivos é explorado em isolamento total. O orçamento desta etapa é
    dividido igualmente entre as tabelas.
    Etapa 2: todas as populações resultantes são reunidas e roda-se o
    MEAMT normal (todas as tabelas ativas, cruzamento livre entre elas)
    pelas gerações restantes.

    Difere do híbrido congelado: lá, os níveis anteriores seguiam
    participando como pais durante as fases intermediárias. Aqui não há
    interação nenhuma até a etapa final."""
    todas_masks = list(range(1, 2 ** n_obj))
    n_tabelas = len(todas_masks)

    gens_final = max(1, int(total_gens * frac_final))
    gens_isoladas_total = total_gens - gens_final
    # cada tabela roda com table_size individuos; pra gastar o mesmo numero
    # de avaliacoes que uma geracao do MEAMT (pop_size), o orcamento de
    # geracoes por tabela e escalado pelo tamanho relativo dela
    table_size = max(3, pop_size // n_tabelas)
    gens_por_tabela = max(1, (gens_isoladas_total * pop_size) // (n_tabelas * table_size))

    print(f"  [cantos isolados] {n_tabelas} tabelas x {gens_por_tabela} gerações cada "
          f"(tamanho {table_size}), depois {gens_final} gerações conjuntas")

    tables = {}
    for mask in todas_masks:
        tables[mask] = creator.SubPopulation(
            evoluir_tabela_isolada(pop_ini, mask, n_obj, table_size, gens_por_tabela, toolbox, cxpb, mutpb)
        )
        tables[mask].score = 0.0

    # Etapa 2: junta tudo e roda MEAMT normal
    max_table_size = {m: table_size for m in todas_masks}
    historico_scores = {}
    archive_holder = [creator.SubPopulation()]

    tables = run_nivel_arquivo_torneio(
        tables, archive_holder, todas_masks, pop_size, gens_final, max_table_size,
        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log
    )

    tables[0] = archive_holder[0]
    return tables

def run_staged_congelado_hibrido(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                                  snapshot_callback=None, lineage_log=None, frac_descongelada=0.4):
    """HÍBRIDO: fases congeladas nível a nível (constrói especialistas
    bons, como run_staged_congelado_torneio) seguidas de uma FASE FINAL
    onde TUDO descongela e evolui junto (como o flat), pra refinar a
    cobertura geral sem perder os especialistas já construídos.

    `frac_descongelada` é a fração do orçamento total reservada pra fase
    final (0.4 = 40% das gerações no final com tudo evoluindo junto; os
    60% restantes divididos igualmente entre as n_obj fases congeladas)."""
    niveis = masks_by_level(n_obj)
    gens_final = max(1, int(total_gens * frac_descongelada))
    gens_congeladas = total_gens - gens_final
    gens_por_fase = max(1, gens_congeladas // n_obj)

    archive_holder = [creator.SubPopulation()]
    tables = {}
    max_table_size = {}
    masks_congeladas = []

    # --- Etapa 1: fases congeladas, nível a nível ---
    for nivel in range(1, n_obj + 1):
        masks_nivel = niveis[nivel]
        base_size = max(3, pop_size // len(masks_nivel))
        if nivel == 1:
            for mask in masks_nivel:
                tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
                max_table_size[mask] = base_size
        else:
            tables_novas = seed_next_level(tables, masks_nivel, base_size, n_obj)
            tables.update(tables_novas)
            for mask in masks_nivel:
                max_table_size[mask] = base_size

        historico_scores = {}
        tables = run_nivel_congelado_torneio(
            tables, archive_holder, masks_nivel, masks_congeladas, pop_size, gens_por_fase,
            max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores, janela,
            snapshot_callback, lineage_log
        )
        masks_congeladas = masks_congeladas + list(masks_nivel)

    # --- Etapa 2: fase final, TUDO descongelado evoluindo junto ---
    todas_masks = list(range(1, 2 ** n_obj))
    base_size = max(3, pop_size // len(todas_masks))
    for mask in todas_masks:
        if mask not in tables:
            tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel_arquivo_torneio(
        tables, archive_holder, todas_masks, pop_size, gens_final, max_table_size,
        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log
    )

    tables[0] = archive_holder[0]
    return tables

def run_staged_congelado_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """Estágios nível a nível COM CONGELAMENTO (ideia do professor):
      Fase 1: SÓ o nível 1 evolui, sozinho, com todo o orçamento da fase.
      Fase 2: nível 1 congela (vira só fonte de pais); nível 2 evolui.
      Fase k: níveis 1..k-1 congelados como pais; nível k evolui.
    Cada nível recebe total_gens/n_obj gerações. Isso replica dentro do
    algoritmo o experimento manual que deu o melhor resultado de
    colaboração: otimizar bem uma tabela especialista primeiro e depois
    usá-la como fonte de material genético."""
    niveis = masks_by_level(n_obj)
    gens_por_fase = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]
    tables = {}
    max_table_size = {}
    masks_congeladas = []

    for nivel in range(1, n_obj + 1):
        masks_nivel = niveis[nivel]

        if nivel == 1:
            base_size = max(3, pop_size // len(masks_nivel))
            for mask in masks_nivel:
                tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
                max_table_size[mask] = base_size
        else:
            base_size = max(3, pop_size // len(masks_nivel))
            tables_novas = seed_next_level(tables, masks_nivel, base_size, n_obj)
            tables.update(tables_novas)
            for mask in masks_nivel:
                max_table_size[mask] = base_size

        historico_scores = {}
        tables = run_nivel_congelado_torneio(
            tables, archive_holder, masks_nivel, masks_congeladas, pop_size, gens_por_fase,
            max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores, janela,
            snapshot_callback, lineage_log
        )

        # ao terminar a fase, este nível vira congelado pras próximas
        masks_congeladas = masks_congeladas + list(masks_nivel)

    tables[0] = archive_holder[0]
    return tables

def run_cumulativo_desde_nivel1(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                                 snapshot_callback=None, lineage_log=None):
    """ESTRATÉGIA 2 (sugestão do professor), na forma exata da anotação:
    começa com SÓ as tabelas de 1 objetivo, depois adiciona as de 2 (ficando
    1+2 ativos), depois as de 3 (ficando 1+2+3), e assim por diante --
    hierarquia cumulativa a partir do nível 1.

    Diferente de run_staged_cumulativo_arquivo_torneio, que começava já com
    níveis 1 E 2 juntos na primeira fase. Diferente também do híbrido
    congelado: aqui NADA congela -- todos os níveis já introduzidos
    continuam evoluindo e recebendo população até o fim.

    São n_obj fases, cada uma com total_gens/n_obj gerações."""
    niveis = masks_by_level(n_obj)
    gens_por_fase = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]

    # Fase 1: SÓ o nível 1
    active_masks = list(niveis[1])
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}

    tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase,
                                        max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores,
                                        janela, snapshot_callback, lineage_log)

    # Fases seguintes: adiciona um nível por vez, mantendo TODOS os anteriores ativos
    for nivel_novo in range(2, n_obj + 1):
        masks_anteriores = list(active_masks)
        masks_novo = niveis[nivel_novo]
        active_masks = masks_anteriores + list(masks_novo)

        base_size = max(3, pop_size // len(active_masks))
        tables_continuadas = {m: tables[m] for m in masks_anteriores if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)
        tables = {**tables_continuadas, **tables_novas}
        max_table_size = {m: base_size for m in active_masks}
        historico_scores = {}

        tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase,
                                            max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores,
                                            janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

def run_staged_cumulativo_arquivo_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """Estágios em crescimento CUMULATIVO (ideia do professor, tipo μ+λ):
    a cada fase, um novo nível entra, mas NENHUM nível anterior sai --
    diferente da janela de 2 níveis (que descarta o nível mais antigo a
    cada fase) e diferente do "flat" (que já começa com todos os níveis
    juntos). No último estágio, todos os níveis estão ativos, igual ao
    flat -- a diferença é que os níveis iniciais têm chance de evoluir
    com menos concorrência antes dos níveis seguintes entrarem, e nada
    do que já evoluiu é descartado no meio do caminho."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]

    # Fase 1: níveis 1 e 2, ambos semeados da população inicial (igual ao staged de hoje)
    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    # Fases seguintes: adiciona 1 nível novo por vez, NUNCA remove os anteriores
    niveis_acumulados = [1, 2]
    for nivel_novo in range(3, n_obj + 1):
        masks_anteriores = [m for lv in niveis_acumulados for m in niveis[lv]]
        niveis_acumulados.append(nivel_novo)
        masks_novo = niveis[nivel_novo]
        active_masks = masks_anteriores + masks_novo

        base_size = max(3, pop_size // len(active_masks))
        # as tabelas de TODOS os níveis anteriores continuam sem reseed
        tables_continuadas = {m: tables[m] for m in masks_anteriores if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)
        tables = {**tables_continuadas, **tables_novas}
        max_table_size = {mask: base_size for mask in active_masks}
        historico_scores = {}

        tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                            toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

def run_staged_pairs_arquivo_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """COM ESTÁGIOS (janela de 2 níveis) + Variante A (recompensa por
    arquivo) + torneio dentro da tabela."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]
    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}

    tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]; masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo
        base_size = max(3, pop_size // len(active_masks))
        tables_cont = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)
        tables = {**tables_cont, **tables_novas}
        max_table_size = {m: base_size for m in active_masks}
        historico_scores = {}
        tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                            toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

def run_flat_arquivo_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """SEM ESTÁGIOS: todas as 2^n_obj-1 tabelas ativas desde o início e o
    tempo todo (nenhuma fase, nenhuma janela de níveis) + Variante A
    (recompensa por arquivo) + torneio. Permite colaboração entre
    quaisquer níveis (ex.: nível 1 com nível 3) o tempo todo, ao custo de
    manter todas as tabelas ativas simultaneamente."""
    num_tables = 2 ** n_obj
    active_masks = list(range(1, num_tables))
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}
    archive_holder = [creator.SubPopulation()]

    tables = run_nivel_arquivo_torneio(tables, archive_holder, active_masks, pop_size, total_gens, max_table_size,
                                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)
    tables[0] = archive_holder[0]
    return tables

# ==========================================
# SEM ESTÁGIOS + PISO POR NÍVEL (piso maior pras tabelas de 1 objetivo)
# ==========================================
def insert_in_tables_niveis_arquivo_piso_variavel(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela=10, lineage_log=None, ids_creditados=None, pisos=None):
    """Igual a insert_in_tables_niveis_arquivo, mas o piso (min_vagas) pode
    variar por tabela via o dict `pisos` (mask -> piso), em vez de um valor
    único pra todo mundo. Default (pisos=None) usa 3 pra todas, igual antes."""
    for mask in masks_ativos:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        mesma, diferente = 0, 0
        for mask in masks_ativos:
            for ind in tables[mask]:
                if id(ind) in offspring_ids:
                    parent_mask = getattr(ind, 'Parent_Table', None)
                    if parent_mask is not None:
                        if parent_mask == mask:
                            mesma += 1
                        else:
                            diferente += 1
        lineage_log.append({"mesma_tabela": mesma, "tabela_diferente": diferente})

    if ids_creditados is None:
        ids_creditados = set()
    for off in offspring:
        if id(off) in ids_creditados:
            parent_mask = getattr(off, 'Parent_Table', None)
            if parent_mask is not None and parent_mask in tables:
                tables[parent_mask].score += 1.0

    for off in offspring:
        off.Parent_Table = None

    if pisos is None:
        pisos = {m: 3 for m in masks_ativos}

    pop_total = sum(max_table_size[m] for m in masks_ativos)
    num_subtables = len(masks_ativos)
    piso_total = sum(pisos[m] for m in masks_ativos)

    pisos_efetivos = dict(pisos)
    if pop_total < piso_total:
        # reduz todos os pisos proporcionalmente ate caber no orcamento
        fator = pop_total / piso_total if piso_total > 0 else 0
        pisos_efetivos = {m: max(1, int(pisos[m] * fator)) for m in masks_ativos}
        print(f"  [AVISO] pop_total={pop_total} menor que soma dos pisos ({piso_total}). "
              f"Reduzindo pisos proporcionalmente (fator={fator:.2f}).")
        piso_total = sum(pisos_efetivos.values())

    scores = [max(0.01, tables[m].score) for m in masks_ativos]
    deltas = []
    for mask in masks_ativos:
        score_atual = tables[mask].score
        janela_tabela = historico_scores.setdefault(mask, deque(maxlen=janela))
        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0
        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    total_delta = sum(deltas)
    vagas_restantes = pop_total - piso_total

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(masks_ativos):
        max_table_size[mask] = pisos_efetivos[mask] + extras[idx]

def run_nivel_arquivo_piso_torneio(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                                    toolbox, cxpb, mutpb, n_obj, historico_scores, janela=10, snapshot_callback=None, lineage_log=None, pisos=None):
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks_ativos, n_obj)
            off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]; off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1); del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2); del off2.fitness.values
            offspring.append(off1); offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        clones_desta_geracao = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_desta_geracao)}
        ids_clones_desta_geracao = set(offspring_to_clone_id.values())
        archive.extend(clones_desta_geracao)
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        ids_sobreviventes_arquivo = {id(ind) for ind in archive if id(ind) in ids_clones_desta_geracao}
        ids_creditados = {oid for oid, cid in offspring_to_clone_id.items() if cid in ids_sobreviventes_arquivo}

        insert_in_tables_niveis_arquivo_piso_variavel(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, ids_creditados, pisos)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def run_flat_arquivo_piso_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None, piso_nivel1=20, piso_outros=3):
    """SEM ESTÁGIOS + piso maior especificamente pras tabelas de 1
    objetivo (nível 1), que antes ficavam grudadas no piso uniforme."""
    num_tables = 2 ** n_obj
    active_masks = list(range(1, num_tables))
    niveis = masks_by_level(n_obj)
    pisos = {}
    for mask in active_masks:
        pisos[mask] = piso_nivel1 if popcount(mask) == 1 else piso_outros

    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    historico_scores = {}
    archive_holder = [creator.SubPopulation()]

    tables = run_nivel_arquivo_piso_torneio(tables, archive_holder, active_masks, pop_size, total_gens, max_table_size,
                                             toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log, pisos)
    tables[0] = archive_holder[0]
    return tables

def run_staged_pairs_arquivo(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """Como run_staged_pairs, mas usando run_nivel_arquivo (VARIANTE A:
    score creditado por contribuição ao arquivo, não por sobrevivência
    local)."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]

    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel_arquivo(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]
        masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo

        base_size = max(3, pop_size // len(active_masks))
        tables_continuadas = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)

        tables = {**tables_continuadas, **tables_novas}
        max_table_size = {mask: base_size for mask in active_masks}
        historico_scores = {}

        tables = run_nivel_arquivo(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                    toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables

# ==========================================
# VARIANTES B e C: mesma orquestração de run_staged_pairs, trocando só a
# função de insert_in_tables_niveis usada dentro de run_nivel
# ==========================================
def run_staged_pairs_diversidade(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """VARIANTE B: peso de alocação multiplicado pela diversidade normalizada."""
    return _run_staged_pairs_generic(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb,
                                      insert_in_tables_niveis_diversidade, janela, snapshot_callback, lineage_log)

def run_staged_pairs_corte(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None, limiar_diversidade=1e-6):
    """VARIANTE C: corte direto pro piso quando diversidade < limiar."""
    def insert_fn(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log):
        return insert_in_tables_niveis_corte(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, limiar_diversidade)
    return _run_staged_pairs_generic(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb,
                                      insert_fn, janela, snapshot_callback, lineage_log)

def _run_nivel_generic(tables, archive_holder, masks_ativos, pop_size, ngen_nivel, max_table_size,
                        toolbox, cxpb, mutpb, n_obj, historico_scores, insert_fn, janela=10, snapshot_callback=None, lineage_log=None, select_fn=None):
    max_fes_nivel = pop_size * ngen_nivel
    fes_count = 0
    clone = toolbox.clone
    mate = toolbox.mate
    mutate = toolbox.mutate
    if select_fn is None:
        select_fn = lambda tbls, masks: select_parents_niveis(tbls, masks)

    while fes_count < max_fes_nivel:
        for mask in masks_ativos:
            print(f"  [Nível {popcount(mask)}] Tabela {mask} -> Score: {tables[mask].score:6.2f} | Tamanho Alocado: {max_table_size[mask]}")

        offspring = []
        while len(offspring) < pop_size:
            parents = select_fn(tables, masks_ativos)
            off1 = clone(parents[0][0])
            off2 = clone(parents[1][0])
            off1.Parent_Table = parents[0][1]
            off2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(off1, off2)
                del off1.fitness.values, off2.fitness.values
            if random.random() < mutpb:
                mutate(off1)
                del off1.fitness.values
            if random.random() < mutpb:
                mutate(off2)
                del off2.fitness.values
            offspring.append(off1)
            offspring.append(off2)

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes_nivel:
                invalid_ind = invalid_ind[:(max_fes_nivel - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            fes_count += len(invalid_ind)

        archive = archive_holder[0]
        archive.extend([clone(ind) for ind in offspring])
        if len(archive) > 0:
            fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
            non_dominated = fronts[0]
            if len(non_dominated) > pop_size:
                truncated = tools.selNSGA2(non_dominated, pop_size)
                archive = creator.SubPopulation(truncated)
            else:
                archive = creator.SubPopulation(non_dominated)
        archive_holder[0] = archive

        insert_fn(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables

def _run_staged_pairs_generic(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, insert_fn, janela=10, snapshot_callback=None, lineage_log=None, select_fn=None):
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]

    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = _run_nivel_generic(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                 toolbox, cxpb, mutpb, n_obj, historico_scores, insert_fn, janela, snapshot_callback, lineage_log, select_fn)

    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]
        masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo

        base_size = max(3, pop_size // len(active_masks))
        tables_continuadas = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)

        tables = {**tables_continuadas, **tables_novas}
        max_table_size = {mask: base_size for mask in active_masks}
        historico_scores = {}

        tables = _run_nivel_generic(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                                     toolbox, cxpb, mutpb, n_obj, historico_scores, insert_fn, janela, snapshot_callback, lineage_log, select_fn)

    tables[0] = archive_holder[0]
    return tables

def run_staged_pairs_torneio(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None):
    """SÓ TORNEIO, sem corte por diversidade: usa a alocação padrão
    (insert_in_tables_niveis, baseada só em score) + seleção por torneio
    binário dentro da tabela vencedora (select_parents_niveis_torneio).
    Isola o efeito do torneio isoladamente, pra comparar com a combinação
    torneio+corte."""
    def select_fn(tables, masks_ativos):
        return select_parents_niveis_torneio(tables, masks_ativos, n_obj)

    return _run_staged_pairs_generic(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb,
                                      insert_in_tables_niveis, janela, snapshot_callback, lineage_log, select_fn)

def run_staged_pairs_torneio_corte(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None, lineage_log=None, limiar_diversidade=1e-6):
    """VARIANTE C + TORNEIO: corte no piso por diversidade colapsada
    (Variante C, já escolhida) combinado com seleção por torneio binário
    dentro da tabela vencedora (mais pressão seletiva local, em vez de
    random.choice)."""
    def insert_fn(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log):
        return insert_in_tables_niveis_corte(tables, masks_ativos, offspring, max_table_size, n_obj, historico_scores, janela, lineage_log, limiar_diversidade)

    def select_fn(tables, masks_ativos):
        return select_parents_niveis_torneio(tables, masks_ativos, n_obj)

    return _run_staged_pairs_generic(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb,
                                      insert_fn, janela, snapshot_callback, lineage_log, select_fn)

def run_staged_pairs_reset_score(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10, snapshot_callback=None):
    """Igual a run_staged_pairs, mas ZERA o .score de TODAS as tabelas
    ativas (inclusive as que continuam de uma fase pra outra) a cada
    transição de fase. Motivo: select_parents_niveis decide o torneio de
    seleção de pais comparando SCORE ABSOLUTO (não a derivada) -- uma
    tabela "veterana" com score acumulado de muitas gerações vence o
    torneio contra uma recém-semeada (score=0) quase sempre, mesmo que a
    derivada já indique que a nova é mais produtiva agora. Resetar o
    histórico_scores (janela) sozinho não corrige isso, porque ele só
    afeta a ALOCAÇÃO de população, não o torneio de pais."""
    niveis = masks_by_level(n_obj)
    num_fases = max(1, n_obj - 1)
    gens_por_fase = max(1, total_gens // num_fases)

    archive_holder = [creator.SubPopulation()]

    active_masks = list(niveis.get(1, [])) + list(niveis.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        tables[mask].score = 0.0
        max_table_size[mask] = base_size
    historico_scores = {}

    tables = run_nivel(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                        toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback)

    for nivel_velho in range(2, n_obj):
        nivel_novo = nivel_velho + 1
        masks_velho = niveis[nivel_velho]
        masks_novo = niveis[nivel_novo]
        active_masks = masks_velho + masks_novo

        base_size = max(3, pop_size // len(active_masks))

        tables_continuadas = {m: tables[m] for m in masks_velho if m in tables}
        tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)

        tables = {**tables_continuadas, **tables_novas}
        for mask in active_masks:
            tables[mask].score = 0.0  # <<< RESET -- a única diferença real vs run_staged_pairs
        max_table_size = {mask: base_size for mask in active_masks}
        historico_scores = {}

        tables = run_nivel(tables, archive_holder, active_masks, pop_size, gens_por_fase, max_table_size,
                            toolbox, cxpb, mutpb, n_obj, historico_scores, janela, snapshot_callback)

    tables[0] = archive_holder[0]
    return tables

def select_parents(tables, num_tables):
    selected = []
    for _ in range(2):
        # randrange economiza microssegundos por chamada em relação ao randint
        random1 = random.randrange(1, num_tables)
        random2 = random.randrange(1, num_tables)

        if len(tables[random1]) == 0: winner = random2
        elif len(tables[random2]) == 0: winner = random1
        elif tables[random1].score >= tables[random2].score:
            winner = random1
        else:
            winner = random2

        ind = random.choice(tables[winner])
        selected.append((ind, winner))
        
    return selected

_REF_POINTS_CACHE = {}

def _ref_points_para_mask(n_ativos, k_desejado):
    """Pontos de referência do NSGA-III dimensionados ao número de
    objetivos ATIVOS da tabela. Escolhe a divisão p que gera pelo menos
    k_desejado pontos sem explodir. Cacheado."""
    chave = (n_ativos, k_desejado)
    if chave in _REF_POINTS_CACHE:
        return _REF_POINTS_CACHE[chave]
    if n_ativos == 1:
        pts = [(1.0,)]
    else:
        pts = None
        for p in range(1, 40):
            cand = tools.uniform_reference_points(n_ativos, p)
            if len(cand) >= k_desejado:
                pts = cand
                break
        if pts is None:
            pts = tools.uniform_reference_points(n_ativos, 4)
    _REF_POINTS_CACHE[chave] = pts
    return pts

def run_cumulativo_multimodal(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                               snapshot_callback=None, usar_nsga3=False, reinit=False,
                               reinit_janela=30, reinit_limiar=1e-3, reinit_frac=0.3):
    """ESTRATÉGIA 2 (hierarquia cumulativa a partir do nível 1) COM as
    alterações voltadas a multimodalidade ligáveis:
      usar_nsga3=True -> seleção interna por NSGA-III mascarado (alt 1)
      reinit=True     -> reinicialização parcial de tabelas presas (alt 3)
    (alt 2, mutação mais forte, entra pelo toolbox.)

    Motivação: no DTLZ3 a hierarquia sozinha piorava (79 presos vs 65 do
    flat) porque material preso em ótimo local era propagado adiante. A
    reinicialização ataca exatamente esse mecanismo -- testa se, com ela,
    a hierarquia deixa de ser um problema nesse tipo de paisagem."""
    niveis = masks_by_level(n_obj)
    gens_por_fase = max(1, total_gens // n_obj)
    sel_fn = sel_nsga3_mascarado if usar_nsga3 else sel_nsga2

    archive_holder = [creator.SubPopulation()]
    historico_qualidade = {}

    active_masks = list(niveis[1])
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_fn(pop_ini, m, base_size, n_obj) for m in active_masks}
    for m in active_masks:
        if not hasattr(tables[m], "score"):
            tables[m].score = 0.0
    max_table_size = {m: base_size for m in active_masks}

    for fase in range(1, n_obj + 1):
        if fase > 1:
            masks_anteriores = list(active_masks)
            masks_novo = niveis[fase]
            active_masks = masks_anteriores + list(masks_novo)
            base_size = max(3, pop_size // len(active_masks))
            tables_cont = {m: tables[m] for m in masks_anteriores if m in tables}
            tables_novas = seed_next_level(tables, masks_novo, base_size, n_obj)
            tables = {**tables_cont, **tables_novas}
            max_table_size = {m: base_size for m in active_masks}

        historico_scores = {}
        _rodar_bloco_multimodal(tables, archive_holder, active_masks, pop_size, gens_por_fase,
                                 max_table_size, toolbox, cxpb, mutpb, n_obj, historico_scores,
                                 historico_qualidade, janela, sel_fn, reinit, reinit_janela,
                                 reinit_limiar, reinit_frac, snapshot_callback)

    tables[0] = archive_holder[0]
    return tables

def _rodar_bloco_multimodal(tables, archive_holder, masks, pop_size, ngen, max_table_size,
                             toolbox, cxpb, mutpb, n_obj, historico_scores, historico_qualidade,
                             janela, sel_fn, reinit, reinit_janela, reinit_limiar, reinit_frac,
                             snapshot_callback):
    """Loop de gerações compartilhado entre a versão flat e a cumulativa."""
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate
    max_fes = pop_size * ngen
    fes = 0

    while fes < max_fes:
        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, masks, n_obj)
            o1, o2 = clone(parents[0][0]), clone(parents[1][0])
            o1.Parent_Table = parents[0][1]; o2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(o1, o2); del o1.fitness.values, o2.fitness.values
            if random.random() < mutpb:
                mutate(o1); del o1.fitness.values
            if random.random() < mutpb:
                mutate(o2); del o2.fitness.values
            offspring.append(o1); offspring.append(o2)

        invalid = [i for i in offspring if not i.fitness.valid]
        if invalid:
            if fes + len(invalid) > max_fes:
                invalid = invalid[:(max_fes - fes)]
                offspring = [i for i in offspring if i.fitness.valid] + invalid
            for ind in invalid:
                ind.fitness.values = toolbox.evaluate(ind)
            fes += len(invalid)

        archive = archive_holder[0]
        clones = [clone(i) for i in offspring]
        o2c = {id(o): id(c) for o, c in zip(offspring, clones)}
        ids_cl = set(o2c.values())
        archive.extend(clones)
        if len(archive) > 0:
            nd = tools.sortNondominated(archive, len(archive), first_front_only=True)[0]
            archive = creator.SubPopulation(tools.selNSGA2(nd, pop_size) if len(nd) > pop_size else nd)
        archive_holder[0] = archive
        ids_sobrev = {id(i) for i in archive if id(i) in ids_cl}
        creditados = {oid for oid, cid in o2c.items() if cid in ids_sobrev}

        for mask in masks:
            sc = tables[mask].score
            tables[mask].extend(offspring)
            tables[mask] = sel_fn(tables[mask], mask, max_table_size[mask], n_obj)
            tables[mask].score = sc

        for off in offspring:
            if id(off) in creditados:
                pm = getattr(off, 'Parent_Table', None)
                if pm is not None and pm in tables:
                    tables[pm].score += 1.0
        for off in offspring:
            off.Parent_Table = None

        if reinit:
            presas = detectar_tabelas_presas(tables, masks, n_obj, historico_qualidade,
                                              reinit_limiar, reinit_janela)
            for mask in presas:
                reinicializar_parcial(tables, mask, n_obj, toolbox, reinit_frac)
                historico_qualidade[mask].clear()

        alocar_por_derivada(tables, masks, max_table_size, n_obj, historico_scores, janela)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

_REF_FULL_CACHE = {}

def _ref_points_cache_full(n_obj, p):
    """Pontos de referencia uniformes no simplex de dimensao COMPLETA."""
    if (n_obj, p) not in _REF_FULL_CACHE:
        _REF_FULL_CACHE[(n_obj, p)] = tools.uniform_reference_points(n_obj, p)
    return _REF_FULL_CACHE[(n_obj, p)]

def i_sde(vals):
    """Shift-Based Density Estimation (Li, Yang & Liu, IEEE TEVC 2014).

    Para cada indivíduo x, desloca todos os outros y ANTES de medir a
    distância: em cada objetivo onde y é melhor que x, o valor de y é
    substituído pelo de x. Isso equivale a ŷ_d = max(y_d, x_d), e portanto

        I_SDE(x) = min_y sqrt( soma_d [ max(0, y_d - x_d) ]^2 )

    ou seja, só as dimensões em que y é PIOR que x contribuem para a
    distância. Consequência: se algum y é melhor ou igual a x em todas as
    dimensões, I_SDE(x) = 0 (densidade infinita) e x é descartado.

    Diferente do crowding distance, que só mede isolamento, o I_SDE embute
    pressão de CONVERGÊNCIA: uma solução mal convergida (ex.: f_ativo=0 com
    g=900 no DTLZ3 -- uma Dominance Resistant Solution) fica com I_SDE
    baixo mesmo estando isolada no espaço, e perde a seleção.

    vals: array (n, m) com os valores de objetivo. Retorna array (n,)."""
    F = np.asarray(vals, dtype=float)
    n = F.shape[0]
    if n <= 1:
        return np.full(n, np.inf)
    # diff[i, j, d] = max(0, F[j, d] - F[i, d])  -> quanto j é PIOR que i em d
    diff = F[None, :, :] - F[:, None, :]
    np.maximum(diff, 0.0, out=diff)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    return dist.min(axis=1)

def sel_sde(individuals, k):
    """Seleção ambiental por SDE: mantém os k indivíduos com maior I_SDE
    (menos "densos" no sentido shiftado). Substituto direto de
    tools.selNSGA2 no arquivo global.

    Preserva a estrutura de frentes: frentes melhores entram inteiras, e o
    SDE só decide o corte dentro da última frente que não cabe."""
    if len(individuals) <= k:
        return list(individuals)

    fronts = tools.sortNondominated(individuals, k)
    chosen = list(chain(*fronts[:-1]))
    restante = k - len(chosen)
    if restante <= 0:
        return chosen[:k]

    ultima = fronts[-1]
    if len(ultima) <= restante:
        return chosen + list(ultima)

    scores = i_sde([ind.fitness.values for ind in ultima])
    ordem = np.argsort(-scores)          # maior I_SDE primeiro
    chosen.extend(ultima[i] for i in ordem[:restante])
    return chosen

def run_flat_multimodal(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                         snapshot_callback=None, usar_nsga3=False, reinit=False,
                         reinit_janela=30, reinit_limiar=1e-3, reinit_frac=0.3,
                         desempate=False, reinit_norma=False, limiar_norma=1.5,
                         masks_subset=None, arquivo_sde=False, arquivo_nsga3=False,
                         ref_p=6, pisos_por_nivel=None):
    """MEAMT flat (todas as tabelas ativas) com as alterações voltadas a
    multimodalidade ligáveis independentemente:
      usar_nsga3=True   -> ALT 1: seleção interna por NSGA-III mascarado
      reinit=True       -> ALT 3: reinicialização por estagnação de qualidade
      desempate=True    -> MELHORIA 2: desempate por objetivos inativos
      reinit_norma=True -> MELHORIA 1: reinicialização por norma alta (1+g)
    (ALT 2, mutação mais forte, entra pelo toolbox build_toolbox_mut.)"""
    todas = list(masks_subset) if masks_subset is not None else list(range(1, 2 ** n_obj))
    base_size = max(3, pop_size // len(todas))
    if usar_nsga3:
        sel_fn = sel_nsga3_mascarado
    elif desempate:
        sel_fn = sel_nsga2_desempate
    else:
        sel_fn = sel_nsga2

    tables = {m: sel_fn(pop_ini, m, base_size, n_obj) for m in todas}
    for m in todas:
        if not hasattr(tables[m], "score"):
            tables[m].score = 0.0
    max_table_size = {m: base_size for m in todas}
    historico_scores = {}
    historico_qualidade = {}
    archive_holder = [creator.SubPopulation()]

    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate
    max_fes = pop_size * total_gens
    fes = 0

    while fes < max_fes:
        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, todas, n_obj)
            o1, o2 = clone(parents[0][0]), clone(parents[1][0])
            o1.Parent_Table = parents[0][1]; o2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(o1, o2); del o1.fitness.values, o2.fitness.values
            if random.random() < mutpb:
                mutate(o1); del o1.fitness.values
            if random.random() < mutpb:
                mutate(o2); del o2.fitness.values
            offspring.append(o1); offspring.append(o2)

        invalid = [i for i in offspring if not i.fitness.valid]
        if invalid:
            if fes + len(invalid) > max_fes:
                invalid = invalid[:(max_fes - fes)]
                offspring = [i for i in offspring if i.fitness.valid] + invalid
            for ind in invalid:
                ind.fitness.values = toolbox.evaluate(ind)
            fes += len(invalid)

        archive = archive_holder[0]
        clones = [clone(i) for i in offspring]
        o2c = {id(o): id(c) for o, c in zip(offspring, clones)}
        ids_cl = set(o2c.values())
        archive.extend(clones)
        if len(archive) > 0:
            nd = tools.sortNondominated(archive, len(archive), first_front_only=True)[0]
            if len(nd) > pop_size:
                # Truncamento do ARQUIVO GLOBAL: e aqui que a distribuicao
                # final e decidida, e o unico ponto que ja opera com TODOS
                # os objetivos.
                #   arquivo_nsga3 -> pontos de referencia de dimensao
                #     completa. Medimos que o gargalo do MEAMT no DTLZ3 e
                #     COBERTURA (24-41% da frente vs 99.5% do NSGA-III), e
                #     pontos de referencia sao o mecanismo que comprovada-
                #     mente resolve distribuicao nesse problema.
                #   arquivo_sde -> pressao de convergencia (anti-DRS).
                if arquivo_nsga3:
                    refs = _ref_points_cache_full(n_obj, ref_p)
                    trunc = tools.selNSGA3(nd, pop_size, ref_points=refs)
                elif arquivo_sde:
                    trunc = sel_sde(nd, pop_size)
                else:
                    trunc = tools.selNSGA2(nd, pop_size)
                archive = creator.SubPopulation(trunc)
            else:
                archive = creator.SubPopulation(nd)
        archive_holder[0] = archive
        ids_sobrev = {id(i) for i in archive if id(i) in ids_cl}
        creditados = {oid for oid, cid in o2c.items() if cid in ids_sobrev}

        for mask in todas:
            sc = tables[mask].score
            tables[mask].extend(offspring)
            tables[mask] = sel_fn(tables[mask], mask, max_table_size[mask], n_obj)
            tables[mask].score = sc

        for off in offspring:
            if id(off) in creditados:
                pm = getattr(off, 'Parent_Table', None)
                if pm is not None and pm in tables:
                    tables[pm].score += 1.0
        for off in offspring:
            off.Parent_Table = None

        if reinit:
            presas = detectar_tabelas_presas(tables, todas, n_obj, historico_qualidade,
                                              reinit_limiar, reinit_janela)
            for mask in presas:
                reinicializar_parcial(tables, mask, n_obj, toolbox, reinit_frac)
                historico_qualidade[mask].clear()

        if reinit_norma:
            for mask in detectar_tabelas_norma_alta(tables, todas, n_obj, limiar_norma):
                reinicializar_parcial(tables, mask, n_obj, toolbox, reinit_frac)

        # pisos_por_nivel: garante orcamento minimo maior as mascaras de
        # nivel baixo. Medimos que sao elas que eliminam DRS (uma DRS e
        # dominada por 265 individuos numa mascara de nivel 1 que exclua
        # seu objetivo "forte", contra 165 numa de nivel 4).
        if pisos_por_nivel:
            pisos = {m: pisos_por_nivel.get(popcount(m), 3) for m in todas}
        else:
            pisos = None
        alocar_por_derivada(tables, todas, max_table_size, n_obj, historico_scores, janela, pisos)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    tables[0] = archive_holder[0]
    return tables

def _run_flat_multimodal_antigo(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, janela=10,
                         snapshot_callback=None, usar_nsga3=False, reinit=False,
                         reinit_janela=30, reinit_limiar=1e-3, reinit_frac=0.3):
    """MEAMT flat (todas as tabelas ativas) com as alterações voltadas a
    multimodalidade ligáveis independentemente:
      usar_nsga3=True -> ALTERAÇÃO 1: seleção interna por NSGA-III mascarado
      reinit=True     -> ALTERAÇÃO 3: reinicialização parcial de tabelas presas
    (ALTERAÇÃO 2, mutação mais forte, entra pelo toolbox construído com
     build_toolbox_mut -- não precisa de flag aqui.)"""
    todas = list(range(1, 2 ** n_obj))
    base_size = max(3, pop_size // len(todas))
    sel_fn = sel_nsga3_mascarado if usar_nsga3 else sel_nsga2

    tables = {m: sel_fn(pop_ini, m, base_size, n_obj) for m in todas}
    for m in todas:
        if not hasattr(tables[m], "score"):
            tables[m].score = 0.0
    max_table_size = {m: base_size for m in todas}
    historico_scores = {}
    historico_qualidade = {}
    archive_holder = [creator.SubPopulation()]

    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate
    max_fes = pop_size * total_gens
    fes = 0

    while fes < max_fes:
        offspring = []
        while len(offspring) < pop_size:
            parents = select_parents_niveis_torneio(tables, todas, n_obj)
            o1, o2 = clone(parents[0][0]), clone(parents[1][0])
            o1.Parent_Table = parents[0][1]; o2.Parent_Table = parents[1][1]
            if random.random() < cxpb:
                mate(o1, o2); del o1.fitness.values, o2.fitness.values
            if random.random() < mutpb:
                mutate(o1); del o1.fitness.values
            if random.random() < mutpb:
                mutate(o2); del o2.fitness.values
            offspring.append(o1); offspring.append(o2)

        invalid = [i for i in offspring if not i.fitness.valid]
        if invalid:
            if fes + len(invalid) > max_fes:
                invalid = invalid[:(max_fes - fes)]
                offspring = [i for i in offspring if i.fitness.valid] + invalid
            for ind in invalid:
                ind.fitness.values = toolbox.evaluate(ind)
            fes += len(invalid)

        archive = archive_holder[0]
        clones = [clone(i) for i in offspring]
        o2c = {id(o): id(c) for o, c in zip(offspring, clones)}
        ids_cl = set(o2c.values())
        archive.extend(clones)
        if len(archive) > 0:
            nd = tools.sortNondominated(archive, len(archive), first_front_only=True)[0]
            archive = creator.SubPopulation(tools.selNSGA2(nd, pop_size) if len(nd) > pop_size else nd)
        archive_holder[0] = archive
        ids_sobrev = {id(i) for i in archive if id(i) in ids_cl}
        creditados = {oid for oid, cid in o2c.items() if cid in ids_sobrev}

        # inserção nas tabelas usando a seleção escolhida
        for mask in todas:
            sc = tables[mask].score
            tables[mask].extend(offspring)
            tables[mask] = sel_fn(tables[mask], mask, max_table_size[mask], n_obj)
            tables[mask].score = sc

        for off in offspring:
            if id(off) in creditados:
                pm = getattr(off, 'Parent_Table', None)
                if pm is not None and pm in tables:
                    tables[pm].score += 1.0
        for off in offspring:
            off.Parent_Table = None

        if reinit:
            presas = detectar_tabelas_presas(tables, todas, n_obj, historico_qualidade,
                                              reinit_limiar, reinit_janela)
            for mask in presas:
                reinicializar_parcial(tables, mask, n_obj, toolbox, reinit_frac)
                historico_qualidade[mask].clear()

        alocar_por_derivada(tables, todas, max_table_size, n_obj, historico_scores, janela)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    tables[0] = archive_holder[0]
    return tables

def build_toolbox_mut(eval_func, ind_size, pop_size, n_obj, eta_mut=20.0, indpb_mult=1.0):
    """ALTERAÇÃO 2: toolbox com mutação parametrizável. eta_mut menor =
    mutação mais "larga" (filhos caem mais longe do pai), indpb_mult
    multiplica a probabilidade por gene. Motivação: escapar dos mínimos
    locais do DTLZ3 é um problema de exploração nas VARIÁVEIS (função g),
    que a decomposição por objetivos não toca -- eta=20 é bem conservador."""
    setup_deap_classes(n_obj)
    tb = base.Toolbox()
    tb.register("attr_float", random.random)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.attr_float, n=ind_size)
    tb.register("population", tools.initRepeat, list, tb.individual, n=pop_size)
    tb.register("evaluate", eval_func)
    tb.register("mate", tools.cxSimulatedBinaryBounded, eta=20.0, low=0.0, up=1.0)
    tb.register("mutate", tools.mutPolynomialBounded, eta=eta_mut, low=0.0, up=1.0,
                indpb=min(1.0, indpb_mult / ind_size))
    tb.register("clone", fast_clone)
    return tb

def detectar_tabelas_presas(tables, masks, n_obj, historico_qualidade, limiar_estagnacao=1e-3, janela=30):
    """ALTERAÇÃO 3 (parte 1): detecta tabelas cuja QUALIDADE (média dos
    objetivos ativos) não melhora há `janela` gerações -- sinal de que
    travaram num ótimo local. Retorna a lista de máscaras presas.

    historico_qualidade: dict mask -> deque das últimas qualidades."""
    presas = []
    for mask in masks:
        tbl = tables.get(mask)
        if not tbl or len(tbl) == 0:
            continue
        ativos = get_active_objs(mask, n_obj)
        if not ativos:
            continue
        qual = sum(sum(ind.fitness.values[i] for i in ativos) / len(ativos) for ind in tbl) / len(tbl)
        h = historico_qualidade.setdefault(mask, deque(maxlen=janela))
        if len(h) >= janela:
            melhora = h[0] - qual   # positivo = melhorou (minimização)
            if melhora < limiar_estagnacao:
                presas.append(mask)
        h.append(qual)
    return presas

def reinicializar_parcial(tables, mask, n_obj, toolbox, frac_mantida=0.3):
    """ALTERAÇÃO 3 (parte 2): mantém os melhores `frac_mantida` da tabela
    e substitui o resto por indivíduos NOVOS aleatórios -- injeta
    diversidade fresca sem perder o que a tabela já conquistou."""
    tbl = tables[mask]
    n = len(tbl)
    if n < 3:
        return
    n_manter = max(1, int(n * frac_mantida))
    melhores = list(sel_nsga2(list(tbl), mask, n_manter, n_obj))
    novos = []
    for _ in range(n - n_manter):
        ind = toolbox.individual()
        ind.fitness.values = toolbox.evaluate(ind)
        novos.append(ind)
    nova = creator.SubPopulation(melhores + novos)
    nova.score = tbl.score
    tables[mask] = nova

def sel_nsga3_mascarado(offspring, mask, max_table_size, nobj):
    """ALTERAÇÃO 1: seleção interna da tabela por NSGA-III (pontos de
    referência) em vez de NSGA-II (crowding distance). Os pontos de
    referência são gerados no espaço dos objetivos ATIVOS da máscara --
    uma tabela de 2 objetivos usa referências 2-D, uma de 5 usa 5-D.

    Motivação: no DTLZ3 multimodal o NSGA-III escapa dos ótimos locais
    (0/300 presos) onde o NSGA-II falha (300/300). Isso testa se essa
    vantagem é composável com a decomposição por tabelas do MEAMT."""
    if len(offspring) < max_table_size:
        return creator.SubPopulation(offspring)

    active_indices = get_active_objs(mask, nobj)
    if not active_indices:
        return creator.SubPopulation(offspring[:max_table_size])

    backups = [ind.fitness.values for ind in offspring]
    # projeta o fitness só nos objetivos ativos (NSGA-III usa todos os
    # componentes do fitness, então zerar não basta -- é preciso reduzir)
    tmp_cls = _get_fit_cls(len(active_indices))
    originais = [ind.fitness for ind in offspring]
    for ind in offspring:
        vals = tuple(ind.fitness.values[i] for i in active_indices)
        f = tmp_cls()
        f.values = vals
        ind.fitness = f

    refs = _ref_points_para_mask(len(active_indices), max_table_size)
    try:
        survivors = tools.selNSGA3(offspring, max_table_size, ref_points=refs)
    except Exception:
        survivors = offspring[:max_table_size]

    for ind, fit_orig, backup in zip(offspring, originais, backups):
        ind.fitness = fit_orig
        ind.fitness.values = backup

    return creator.SubPopulation(survivors)

_FIT_CLS_CACHE = {}

def _get_fit_cls(n):
    """Classe de fitness temporária com n objetivos (todos minimização),
    usada pra projetar indivíduos no subespaço ativo da máscara."""
    if n in _FIT_CLS_CACHE:
        return _FIT_CLS_CACHE[n]
    nome = f"_FitMinProj{n}"
    if not hasattr(creator, nome):
        creator.create(nome, base.Fitness, weights=(-1.0,) * n)
    cls = getattr(creator, nome)
    _FIT_CLS_CACHE[n] = cls
    return cls

def sel_aresta(offspring, mask, max_table_size, nobj, tol_rel=0.05):
    """Regra de armazenamento da tabela, na forma exata:
       "contanto que f_ativo seja ~0 e o ponto esteja no Pareto,
        quero os objetivos INATIVOS o mais diversos possivel".

    f_ativo e FILTRO BINARIO, nao criterio de ordenacao. Essa e a
    diferenca central em relacao a sel_nsga2: ordenar por f_ativo na
    aresta e inutil, porque ali f_ativo nao mede posicao no arco. Medido
    no DTLZ3: na aresta f0=0 vale f0 = 6.123e-17 * f1 EXATAMENTE (o erro
    de cos(pi/2) escalado por f1), entao ordenar por f0 equivale a
    ordenar por f1 e a tabela colapsa numa ponta do arco. Zerando f0 o
    criterio some e a ordem vira arbitraria -- colapsa na outra ponta.

    Etapas:
      1. FILTRO regiao: f_ativo/||f|| <= tol_rel (esta na aresta/face)
      2. FILTRO Pareto: nao-dominado no espaco COMPLETO (convergiu; um
         ponto com g alto e dominado por um de mesma direcao com g=0)
      3. DIVERSIDADE: entre os aprovados, truncamento iterativo nas
         direcoes normalizadas dos objetivos INATIVOS -- remove um por vez
         o mais amontoado e recalcula (truncamento do SPEA2), que espalha
         de verdade, ao contrario de crowding distance em lote.
    Se o filtro deixar menos que k, completa com os melhores por
    f_ativo/||f||.
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]
    if not inativos:
        return sel_nsga2(offspring, mask, max_table_size, nobj)

    nor = [math.sqrt(sum(v * v for v in ind.fitness.values)) for ind in offspring]
    ativo_rel = [sum(ind.fitness.values[i] for i in ativos) / max(nv, 1e-12)
                 for ind, nv in zip(offspring, nor)]

    # 1) filtro de regiao
    idx = [i for i in range(n) if ativo_rel[i] <= tol_rel]
    if len(idx) < max_table_size:
        idx = sorted(range(n), key=lambda i: ativo_rel[i])[:max(max_table_size, len(idx))]

    # 2) filtro de Pareto no espaco completo
    sub = [offspring[i] for i in idx]
    if len(sub) > max_table_size:
        fronts = tools.sortNondominated(sub, len(sub))
        acc = []
        for f in fronts:
            if acc and len(acc) + len(f) > max(max_table_size, len(sub) // 2):
                break
            acc.extend(f)
            if len(acc) >= max_table_size:
                break
        if len(acc) >= max_table_size:
            sub = acc
    if len(sub) <= max_table_size:
        return creator.SubPopulation(sub)

    # 3) diversidade maxima nos INATIVOS (direcoes normalizadas)
    P = np.array([list(ind.fitness.values) for ind in sub], dtype=float)
    U = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    X = U[:, inativos]
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)
    vivos = np.ones(len(sub), dtype=bool)
    while vivos.sum() > max_table_size:
        act = np.flatnonzero(vivos)
        viz = D[np.ix_(vivos, vivos)].min(axis=1)
        vivos[act[int(np.argmin(viz))]] = False
    return creator.SubPopulation([sub[i] for i in np.flatnonzero(vivos)])

def sel_truncamento_iterativo(offspring, mask, max_table_size, nobj, fator=3):
    """Guarda os pontos MAIS DIVERSOS, por truncamento iterativo.

    Por que nao crowding distance: ela seleciona EM LOTE os k de maior
    valor -- pega os extremos (inf) e os que por acaso tem vizinhos
    distantes naquele instante, sem garantir espalhamento. Recalculada a
    cada geracao sem memoria, colapsa por realimentacao (medido: arestas
    terminando com 8 de 9 faixas vazias).

    Aqui, enquanto sobrar gente, remove UM ponto por vez -- sempre o que
    tem o vizinho mais proximo -- e recalcula. E o truncamento do SPEA2, e
    converge para um conjunto bem espalhado.

    Distancias medidas nas DIRECOES NORMALIZADAS (f/||f||) para que g nao
    contamine: sem isso, "direcao rara" e "g alto" sao indistinguiveis.
    Convergencia entra na etapa 1, que corta por (objetivo ativo
    normalizado, norma).
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    # etapa 1: convergencia (regiao da mascara + proximidade da frente)
    # ETAPA 1 em duas peneiras, nesta ordem:
    #   (a) REGIAO: mantem so quem esta perto da regiao que a mascara
    #       define -- objetivo ativo normalizado pequeno. Sem isso a
    #       tabela deixa de respeitar a propria mascara (medido: a tabela
    #       que MINIMIZA f0 terminava com o maior f0 das tres, 0.647).
    #   (b) CONVERGENCIA: entre os da regiao, mantem os de menor norma
    #       (=1+g), com margem relativa para nao cortar pontos bons.
    nor = [math.sqrt(sum(v * v for v in ind.fitness.values)) for ind in offspring]
    ativo_rel = [sum(ind.fitness.values[i] for i in ativos) / max(nv, 1e-12)
                 for ind, nv in zip(offspring, nor)]

    # a peneira de regiao tem que CORTAR: se `fator*k` >= len(pool) ela
    # nao filtra nada. Este foi o mesmo erro cometido em varias versoes
    # anteriores -- aqui o alvo e limitado a uma fracao do pool.
    ordem_regiao = sorted(range(n), key=lambda i: ativo_rel[i])
    n_regiao = max(max_table_size, min(int(fator * max_table_size), max(max_table_size, n // 2)))
    idx_regiao = ordem_regiao[:n_regiao]

    nor_reg = [nor[i] for i in idx_regiao]
    melhor = min(nor_reg)
    idx_ok = [i for i in idx_regiao if nor[i] <= melhor * 1.05]
    if len(idx_ok) < max_table_size:
        idx_ok = sorted(idx_regiao, key=lambda i: nor[i])[:max_table_size]
    cand = [offspring[i] for i in idx_ok]
    if len(cand) <= max_table_size:
        return creator.SubPopulation(cand)

    # etapa 2: truncamento iterativo nas direcoes normalizadas
    eixos = inativos if inativos else list(range(nobj))
    P = np.array([[v for v in ind.fitness.values] for ind in cand], dtype=float)
    nor = np.linalg.norm(P, axis=1, keepdims=True)
    U = P / np.maximum(nor, 1e-12)
    X = U[:, eixos]
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)

    vivos = np.ones(len(cand), dtype=bool)
    while vivos.sum() > max_table_size:
        sub = D[np.ix_(vivos, vivos)]
        viz = sub.min(axis=1)
        idx_local = int(np.argmin(viz))          # o mais amontoado
        idx_global = np.flatnonzero(vivos)[idx_local]
        vivos[idx_global] = False

    return creator.SubPopulation([cand[i] for i in np.flatnonzero(vivos)])

def sel_div_normalizada(offspring, mask, max_table_size, nobj, fator=3):
    """Convergencia + diversidade ANGULAR (direcoes normalizadas).

    O problema que isso resolve: nos valores BRUTOS dos objetivos, "estar
    numa direcao rara" e "ter g alto" sao indistinguiveis -- os dois fazem
    o ponto parecer isolado. Medido: numa populacao realista, a 1a frente
    de Pareto tinha norma media 20.3 (max 50.3), porque um ponto inflado
    numa direcao unica nao e dominado por ninguem.

    Aqui os dois sinais sao separados:
      etapa 1 (convergencia): ordena pela NORMA do vetor de objetivos, que
        no DTLZ2/3/4 vale exatamente 1+g -- mede g diretamente, sem
        depender de haver competidor na mesma direcao.
      etapa 2 (diversidade): crowding distance nos objetivos INATIVOS das
        DIRECOES NORMALIZADAS (f/||f||), onde o fator (1+g) sumiu. Assim
        "isolado" significa so isolamento angular.
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    # --- etapa 1: convergencia pela norma (= 1+g) ---
    # o alvo tem que CORTAR de verdade: `fator*k` limitado a metade do
    # pool. Sem isso, com pool=120 e k=60 o alvo virava 119 e a etapa 1
    # deixava passar 59 dos 60 pontos ruins.
    # ordenar SO pela norma ignora a mascara: seleciona pontos convergidos
    # em qualquer lugar da esfera, nao na regiao que a tabela representa
    # (medido: a tabela de f2 terminava com f2 medio = 1.0, o oposto do
    # que deveria). A chave combina os dois: primeiro o objetivo ATIVO
    # (define a regiao), depois a norma (define a convergencia).
    alvo = max(max_table_size, min(int(fator * max_table_size), n // 2))
    def chave_conv(ind):
        ativo = sum(ind.fitness.values[i] for i in ativos)
        nv = math.sqrt(sum(v * v for v in ind.fitness.values))
        return (ativo / max(nv, 1e-12), nv)
    candidatos = sorted(offspring, key=chave_conv)[:alvo]

    if not inativos or len(candidatos) <= max_table_size:
        return creator.SubPopulation(candidatos[:max_table_size])

    # --- etapa 2: diversidade nas DIRECOES normalizadas ---
    backups = [ind.fitness.values for ind in candidatos]
    for ind in candidatos:
        nv = math.sqrt(sum(v * v for v in ind.fitness.values))
        if nv > 1e-12:
            ind.fitness.values = tuple(v / nv for v in ind.fitness.values)
    _assign_crowding_dist_active(candidatos, inativos)
    escolhidos = sorted(candidatos, key=lambda i: i.fitness.crowding_dist, reverse=True)[:max_table_size]
    for ind, b in zip(candidatos, backups):
        ind.fitness.values = b
    return creator.SubPopulation(escolhidos)

def sel_domfull_depois_div(offspring, mask, max_table_size, nobj, fator=3):
    """DUAS ETAPAS com dominancia COMPLETA (nao mascarada) na etapa 1.

    Etapa 1 -- CONVERGENCIA: sortNondominated usando TODOS os objetivos.
    Um ponto com g alto e dominado por outro na mesma direcao com g baixo,
    porque no DTLZ3 todo objetivo escala com (1+g). A dominancia mascarada
    NAO enxerga isso: na aresta f0=0 o ponto zera f0 via angulo e o fator
    (1+g) multiplica zero, entao f_ativo fica ~0 tanto pra g=0 quanto pra
    g=2000 (medido: 3.9e-17 vs 7.9e-14, ambos "zero").

    Etapa 2 -- DIVERSIDADE: entre os sobreviventes, crowding distance nos
    objetivos INATIVOS, pra espalhar ao longo da regiao da mascara.
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    # --- etapa 1: dominancia COMPLETA (todos os objetivos) ---
    # NAO usar um alvo inflado por `fator`: se ele exceder o tamanho da
    # primeira frente, o loop acumula a frente seguinte (os DOMINADOS) e a
    # etapa 2 acaba escolhendo entre bons e ruins misturados -- preferindo
    # os ruins, que tem valores absolutos maiores e "parecem" isolados.
    # Medido: 1a frente = 60 bons, 2a = 60 ruins; com alvo=180 a selecao
    # devolvia 2 bons e 58 ruins. Acumula-se apenas o minimo necessario.
    fronts = tools.sortNondominated(offspring, max_table_size)
    candidatos = []
    for f in fronts:
        if candidatos and len(candidatos) + len(f) > max(max_table_size, int(fator * max_table_size)):
            break
        candidatos.extend(f)
        if len(candidatos) >= max_table_size:
            break

    if not inativos or len(candidatos) <= max_table_size:
        return creator.SubPopulation(candidatos[:max_table_size])

    # --- etapa 2: diversidade nos objetivos inativos ---
    _assign_crowding_dist_active(candidatos, inativos)
    escolhidos = sorted(candidatos, key=lambda i: i.fitness.crowding_dist, reverse=True)
    return creator.SubPopulation(escolhidos[:max_table_size])

def sel_domfull_depois_div(offspring, mask, max_table_size, nobj, fator=3):
    """DUAS ETAPAS: dominancia COMPLETA (todos os objetivos) para
    convergencia, depois diversidade nos objetivos INATIVOS da mascara.

    A chave: no DTLZ3 todo objetivo escala com (1+g), entao um ponto com g
    alto e DOMINADO por um de mesma direcao com g=0. A mascara esconde
    isso -- na aresta f0=0 o ponto zera f0 pelo angulo e o fator (1+g)
    multiplica zero, sumindo. Por isso ordenar pelo objetivo ATIVO nao
    distingue g (medido: bom tem f0=3.9e-17 e ruim tem f0=7.9e-14, com
    normas 1.0 e 2003). Ja a dominancia com TODOS os objetivos separa os
    dois imediatamente.

    Etapa 1: sortNondominated sem mascara -> mantem as melhores frentes
             ate juntar `fator*k` individuos (convergencia).
    Etapa 2: crowding distance nos objetivos INATIVOS da mascara ->
             escolhe os k finais (espalhamento na regiao da mascara).
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    # --- etapa 1: dominancia com TODOS os objetivos ---
    # o alvo nunca pode chegar em n: se `fator*k` >= len(pool), o loop
    # aceita TODAS as frentes e a etapa 1 nao filtra nada (bug medido:
    # com k=60 e pool=120, alvo=180 deixava passar os 60 ruins).
    alvo = min(max(max_table_size, int(fator * max_table_size)), max(max_table_size, n - 1))
    fronts = tools.sortNondominated(offspring, alvo)
    candidatos = []
    for f in fronts:
        if candidatos and len(candidatos) + len(f) > alvo:
            break
        candidatos.extend(f)
        if len(candidatos) >= alvo:
            break

    if not inativos or len(candidatos) <= max_table_size:
        return creator.SubPopulation(candidatos[:max_table_size])

    # --- etapa 2: diversidade nos objetivos inativos da mascara ---
    _assign_crowding_dist_active(candidatos, inativos)
    escolhidos = sorted(candidatos, key=lambda i: i.fitness.crowding_dist, reverse=True)
    return creator.SubPopulation(escolhidos[:max_table_size])

def sel_dom_depois_div(offspring, mask, max_table_size, nobj, fator=3):
    """DUAS ETAPAS: primeiro CONVERGENCIA (dominancia mascarada), depois
    DIVERSIDADE (crowding nos objetivos inativos).

    Etapa 1: ordena por dominancia no(s) objetivo(s) ativo(s) -- SEM
    arredondar -- e mantem os `fator*k` melhores. Isso elimina pontos com
    g elevado antes de qualquer criterio de diversidade, porque no DTLZ3
    todo objetivo escala com (1+g): g maior => f_ativo maior => perde aqui.

    Etapa 2: entre os sobreviventes (todos com f_ativo praticamente
    otimo), usa crowding distance nos objetivos INATIVOS para escolher os
    k finais, espalhando ao longo da regiao que a mascara define.

    Motivacao: aplicar so a diversidade inativa tem vies sistematico pro-g
    (um ponto com g maior tem f_inativos maiores e "parece" mais isolado).
    Medido: a norma das tabelas ficava em 1.002 por ~180 geracoes e depois
    subia para 1.2 em 300 -- amplificacao lenta de desvios infinitesimais.
    O corte por dominancia antes remove esse viés na origem.
    """
    n = len(offspring)
    if n <= max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    # --- etapa 1: corte por convergencia nos objetivos ativos ---
    corte = min(n, max(max_table_size, int(fator * max_table_size)))
    chave = lambda ind: sum(ind.fitness.values[i] for i in ativos)
    candidatos = sorted(offspring, key=chave)[:corte]

    if not inativos or len(candidatos) <= max_table_size:
        return creator.SubPopulation(candidatos[:max_table_size])

    # --- etapa 2: diversidade nos objetivos inativos ---
    _assign_crowding_dist_active(candidatos, inativos)
    escolhidos = sorted(candidatos, key=lambda i: i.fitness.crowding_dist, reverse=True)
    return creator.SubPopulation(escolhidos[:max_table_size])

def sel_nsga2_diversidade_inativa(offspring, mask, max_table_size, nobj, tol=1e-9):
    """Seleção mascarada que preserva DIVERSIDADE nos objetivos inativos.

    Motivação (medida no DTLZ3 n=5): uma tabela de 1 objetivo zera f_ativo
    e a partir daí TODOS empatam -- a crowding distance é calculada só
    naquele eixo, onde todo mundo vale 0, e a população colapsa num único
    ponto (std dos genes = 0.0000). Pior: 4 das 5 tabelas de nível 1
    colapsaram no MESMO vértice, porque nada as diferencia.

    Aqui, quando há EMPATE EXATO no(s) objetivo(s) ativo(s), o desempate
    é por crowding distance calculada nos objetivos INATIVOS -- preserva
    espalhamento dentro da face que a máscara domina, em vez de escolher
    um ponto.

    BUG CORRIGIDO: a primeira versão chamava tools.sortNondominated direto
    nos valores REAIS (todos os objetivos), não mascarados -- então a
    dominância via o problema completo, não só o objetivo ativo, e podia
    preferir indivíduos com o objetivo ativo PIOR (bastava serem
    Pareto-ótimos no problema de 3 objetivos). Confirmado numericamente:
    pra mask=1, f0 médio ia de 0.17 (antes) pra 0.55 (depois) -- a seleção
    piorava o único objetivo que deveria minimizar. Agora, como sel_nsga2,
    os objetivos inativos são zerados ANTES do sortNondominated (dominância
    correta, só nos ativos) e os valores reais só voltam pra calcular a
    diversidade nos inativos no desempate.
    """
    if len(offspring) < max_table_size:
        return creator.SubPopulation(offspring)
    ativos = get_active_objs(mask, nobj)
    if not ativos:
        return creator.SubPopulation(offspring[:max_table_size])
    inativos = [i for i in range(nobj) if i not in set(ativos)]

    backups = [ind.fitness.values for ind in offspring]
    if inativos:
        for ind in offspring:
            vals = list(ind.fitness.values)
            for idx in inativos:
                vals[idx] = 0.0
            # ARREDONDA os ativos: sem isso, residuos de ponto flutuante
            # (1e-16 vs 2e-16) fazem cada individuo dominar o seguinte, o
            # sortNondominated devolve N frentes UNITARIAS, a ultima frente
            # tem 1 elemento e a condicao len(ultima)>k nunca dispara --
            # o desempate por diversidade jamais roda. Confirmado: 200
            # pontos espalhados num arco viravam 30 frentes de tamanho 1.
            for idx in ativos:
                vals[idx] = round(vals[idx], 9)
            ind.fitness.values = tuple(vals)

    fronts = tools.sortNondominated(offspring, max_table_size)
    for f in fronts:
        _assign_crowding_dist_active(f, ativos)

    chosen = list(chain(*fronts[:-1]))
    k = max_table_size - len(chosen)

    if k > 0:
        ultima = fronts[-1]
        if inativos and len(ultima) > k:
            # restaura valores REAIS só pra medir diversidade nos inativos
            for ind, backup in zip(offspring, backups):
                if ind in ultima:
                    ind.fitness.values = backup
            grupos = {}
            for ind in ultima:
                chave = tuple(round(ind.fitness.values[i] / max(tol, 1e-12)) for i in ativos)
                grupos.setdefault(chave, []).append(ind)
            for g in grupos.values():
                if len(g) > 1:
                    _assign_crowding_dist_active(g, inativos)
                    for ind in g:
                        ind.fitness.div_inativa = ind.fitness.crowding_dist
                else:
                    g[0].fitness.div_inativa = float("inf")
            # re-mascara pra recalcular crowding dist ATIVA corretamente
            for ind in ultima:
                vals = list(ind.fitness.values)
                for idx in inativos:
                    vals[idx] = 0.0
                ind.fitness.values = tuple(vals)
            _assign_crowding_dist_active(ultima, ativos)
            # PRIORIDADE INVERTIDA: quando todos empatam no objetivo ativo,
            # a crowding dist ATIVA e degenerada (quase todos 0, extremos
            # inf) e nao significa nada -- se ela vier primeiro na chave,
            # domina a ordenacao e o criterio de diversidade nunca decide.
            # Aqui div_inativa vem primeiro para os que estao em grupos
            # empatados; a crowding ativa so desempata o resto.
            ultima = sorted(ultima,
                            key=lambda i: (getattr(i.fitness, "div_inativa", 0.0),
                                           i.fitness.crowding_dist),
                            reverse=True)
        else:
            ultima = sorted(ultima, key=lambda i: i.fitness.crowding_dist, reverse=True)
        chosen.extend(ultima[:k])

    for ind, backup in zip(offspring, backups):
        ind.fitness.values = backup

    return creator.SubPopulation(chosen)

def sel_nsga2(offspring, mask, max_table_size, nobj):
    if len(offspring) < max_table_size:
        return creator.SubPopulation(offspring)

    backups = [ind.fitness.values for ind in offspring]
    
    inactive_indices = get_inactive_objs(mask, nobj)
    active_indices = get_active_objs(mask, nobj)
    
    if inactive_indices:
        for ind in offspring:
            vals = list(ind.fitness.values)
            for idx in inactive_indices:
                vals[idx] = 0.0
            ind.fitness.values = tuple(vals)

    survivors = _sel_nsga2_active(offspring, max_table_size, active_indices)

    for ind, backup in zip(offspring, backups):
        ind.fitness.values = backup

    return creator.SubPopulation(survivors)

def insert_in_tables(tables, num_tables, offspring, max_table_size, n_obj, historico_scores, janela=10):
    # 1. Inserção normal e truncamento (Preservando o histórico de score)
    for i in range(1, num_tables):
        current_score = tables[i].score  
        tables[i].extend(offspring)
        tables[i] = sel_nsga2(tables[i], i, max_table_size[i], n_obj)
        tables[i].score = current_score  

    # 2. Rastreamento dos Filhos Sobreviventes + Premiação
    # Cada indivíduo do offspring que sobreviveu ao truncamento NSGA2 de uma
    # tabela dá exatamente +1 de score para a tabela de ORIGEM dele
    # (Parent_Table) -- sem peso de diversidade, só a contagem bruta de
    # quantos filhos aquela tabela conseguiu "colocar" nas tabelas.
    offspring_ids = {id(off) for off in offspring}
    for i in range(1, num_tables):
        for ind in tables[i]:
            if id(ind) in offspring_ids:
                parent_table = getattr(ind, 'Parent_Table', None)
                if parent_table is not None:
                    tables[parent_table].score += 1.0

    # 3. Limpeza de memória
    for off in offspring:
        off.Parent_Table = None

    # ==========================================
    # 4. ALOCAÇÃO DINÂMICA POR DERIVADA VIA SLIDING WINDOW DE SCORE
    # ==========================================
    # Em vez de EMA do delta bruto, mantemos uma janela deslizante das
    # últimas `janela` gerações de score de cada tabela. A derivada é
    # score_atual - média(janela anterior) -- compara o score de agora
    # contra a média recente, em vez de só o valor da geração passada.
    # Isso dá uma baseline mais estável (menos sensível a um pico isolado
    # numa única geração) com um corte de memória rígido de `janela`
    # gerações, em vez do decaimento suave/indefinido do EMA.
    pop_total = sum(max_table_size[1:])
    num_subtables = num_tables - 1
    min_vagas = 3  # piso desejado (garante que nenhuma tabela feche as portas)

    effective_min_vagas = min_vagas
    if pop_total < min_vagas * num_subtables:
        effective_min_vagas = max(1, pop_total // num_subtables)
        print(f"  [AVISO] pop_total={pop_total} é pequeno demais para manter "
              f"min_vagas={min_vagas} em {num_subtables} tabelas. "
              f"Usando piso efetivo de {effective_min_vagas} nesta geração "
              f"(considere aumentar pop_size ou reduzir num_tables/min_vagas).")

    deltas = []
    for i in range(1, num_tables):
        score_atual = tables[i].score
        janela_tabela = historico_scores.setdefault(i, deque(maxlen=janela))

        if len(janela_tabela) > 0:
            media_anterior = sum(janela_tabela) / len(janela_tabela)
            derivada = score_atual - media_anterior
        else:
            derivada = 0.0  # primeira geração: sem histórico ainda, neutro

        janela_tabela.append(score_atual)
        deltas.append(max(0.01, derivada))

    total_delta = sum(deltas)
    vagas_restantes = pop_total - (effective_min_vagas * num_subtables)

    if vagas_restantes > 0 and total_delta > 0:
        proporcoes = [d / total_delta for d in deltas]
        extras_exatos = [p * vagas_restantes for p in proporcoes]
        extras = [int(e) for e in extras_exatos]
        falta = vagas_restantes - sum(extras)

        # método dos maiores restos: sem viés estrutural pra nenhuma tabela
        ordem_por_resto = sorted(
            range(num_subtables),
            key=lambda idx: extras_exatos[idx] - extras[idx],
            reverse=True,
        )
        for idx in ordem_por_resto[:falta]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, i in enumerate(range(1, num_tables)):
        max_table_size[i] = effective_min_vagas + extras[idx]
# ==========================================
# 3. LOOP EVOLUTIVO (O CORAÇÃO DO ALGORITMO)
# ==========================================
def run(
    tables,
    num_tables,
    pop_size,
    ngen,
    max_table_size,
    toolbox,
    cxpb,
    mutpb,
    n_obj,
    snapshot_callback=None,
    janela=10,
):
    max_fes = pop_size * ngen
    fes_count = 0

    # historico_scores guarda, por tabela, a janela deslizante dos últimos
    # `janela` valores de score -- serve de baseline pro cálculo da derivada
    # em insert_in_tables. Persiste durante todo o run() (passado por
    # referência, atualizado dentro de insert_in_tables).
    historico_scores = {}
    
    # ==========================================
    # PREPARAÇÃO DO ARQUIVO EXTERNO (TABELA 0)
    # ==========================================
    tables[0] = creator.SubPopulation()
        
    # Salva a população inicial na Tabela 0 logo de cara
    iniciais_unicos = {
        id(ind): ind
        for i in range(1, num_tables)
        for ind in tables[i]
    }
    todas_iniciais = list(iniciais_unicos.values())
    if todas_iniciais:
        fronts_ini = tools.sortNondominated(todas_iniciais, len(todas_iniciais), first_front_only=True)
        tables[0].extend(fronts_ini[0])

    if snapshot_callback is not None:
        snapshot_callback(tables)

    # Loop principal
    while fes_count < max_fes:
        offspring = []
        for i in range(1, num_tables):
            print(f"  Tabela {i} -> Score: {tables[i].score:6.2f} | Tamanho Alocado: {max_table_size[i]}")
        while len(offspring) < pop_size:
            parents = select_parents(tables, num_tables)

            off1 = toolbox.clone(parents[0][0])
            off2 = toolbox.clone(parents[1][0])
            
            off1.Parent_Table = parents[0][1]
            off2.Parent_Table = parents[1][1]

            if random.random() < cxpb:
              toolbox.mate(off1, off2)
              del off1.fitness.values, off2.fitness.values

            if random.random() < mutpb:
              toolbox.mutate(off1)
              del off1.fitness.values
            if random.random() < mutpb:
              toolbox.mutate(off2)
              del off2.fitness.values
        
            offspring.extend([off1, off2])
        
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        
        if invalid_ind:
            if fes_count + len(invalid_ind) > max_fes:
                invalid_ind = invalid_ind[:(max_fes - fes_count)]
                offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
                
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                 ind.fitness.values = fit
            
            fes_count += len(invalid_ind)

        # ==========================================
        # ATUALIZAÇÃO DO ARQUIVO EXTERNO (TABELA 0) COM TAMANHO FIXO
        # ==========================================
        tables[0].extend([toolbox.clone(ind) for ind in offspring])
        
        if len(tables[0]) > 0:
            fronts = tools.sortNondominated(tables[0], len(tables[0]), first_front_only=True)
            non_dominated = fronts[0]
            
            if len(non_dominated) > pop_size:
                truncated_archive = tools.selNSGA2(non_dominated, pop_size)
                tables[0] = creator.SubPopulation(truncated_archive)
            else:
                tables[0] = creator.SubPopulation(non_dominated)
                
            
        # A evolução continua nas tabelas dinâmicas (Tabelas 1 até num_tables-1)
        insert_in_tables(tables, num_tables, offspring, max_table_size, n_obj, historico_scores, janela)

        if snapshot_callback is not None:
            snapshot_callback(tables)
        
    return tables
