"""MEAMT HIERARQUICO -- versao das anotacoes do professor.

Hierarquia CUMULATIVA a partir do nivel 1: comeca so com as tabelas de 1
objetivo, depois adiciona as de 2 (ficando 1+2 ativos), depois as de 3, e
assim por diante. Nada congela -- todos os niveis ja introduzidos seguem
evoluindo (run_cumulativo_desde_nivel1).

Inclui tambem as variantes com CONGELAMENTO, em que cada nivel, apos sua
fase, deixa de receber filhos e passa a servir so como fonte de pais
(run_staged_congelado_torneio), e a hibrida, que termina com uma fase em
que tudo descongela (run_staged_congelado_hibrido).

Selecao: dominancia mascarada (NSGA-II com os objetivos inativos zerados),
score creditado por contribuicao ao arquivo global, e alocacao de populacao
por derivada do score em janela deslizante."""
import copy
import math
import random
from itertools import chain
from collections import deque

import numpy as np
from deap import creator, base, tools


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


_INACTIVE_OBJS_CACHE = {}
_ACTIVE_OBJS_CACHE = {}
_REF_POINTS_CACHE = {}
_REF_FULL_CACHE = {}
_FIT_CLS_CACHE = {}


def setup_deap_classes(n_obj):
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", ConstraintFitness, weights=(-1.0,) * n_obj)
        creator.create("Individual", list, fitness=creator.FitnessMin, Parent_Table=None)
        creator.create("SubPopulation", list, score=0.0)


def fast_clone(ind):
    new_ind = creator.Individual(ind)              # copia os genes (floats, imutáveis)
    if ind.fitness.valid:
        new_ind.fitness.values = ind.fitness.values
    new_ind.fitness.constraint_violation = getattr(
        ind.fitness, "constraint_violation", 0.0
    )
    new_ind.Parent_Table = ind.Parent_Table
    return new_ind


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


def popcount(m):
    return bin(m).count("1")


def get_active_objs(mask, n_obj):
    """Complemento de get_inactive_objs: índices dos objetivos ATIVOS para esta máscara."""
    key = (mask, n_obj)
    if key not in _ACTIVE_OBJS_CACHE:
        inactive = set(get_inactive_objs(mask, n_obj))
        _ACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if i not in inactive]
    return _ACTIVE_OBJS_CACHE[key]


def get_inactive_objs(mask, n_obj):
    """Retorna estritamente os índices que devem ser zerados. Ignora os ativos."""
    key = (mask, n_obj)
    if key not in _INACTIVE_OBJS_CACHE:
        _INACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if not ((mask >> i) & 1)]
    return _INACTIVE_OBJS_CACHE[key]


def masks_by_level(n_obj):
    """Retorna {nivel: [lista de máscaras com esse popcount]}, nivel de 1 a n_obj."""
    niveis = {}
    for m in range(1, 2 ** n_obj):
        k = popcount(m)
        niveis.setdefault(k, []).append(m)
    return niveis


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
