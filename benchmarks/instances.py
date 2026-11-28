"""Configuration of the benchmark, shared by the Python scripts.
(The MATLAB scripts repeat the same list; if you change it here, change it there too.)"""

# problem -> numbers of objectives
INSTANCES = {
    "DTLZ1": (3, 5, 10), "DTLZ2": (3, 5, 10), "DTLZ3": (3, 5, 10), "DTLZ4": (3, 5, 10),
    "DTLZ5": (3,),
    "MaF1": (3, 5, 10), "MaF2": (3, 5, 10), "MaF4": (3, 5, 10), "MaF5": (3, 5, 10), "MaF7": (3, 5, 10),
    "WFG1": (3, 5, 10), "WFG2": (3, 5, 10),
    "IDTLZ1": (3, 5, 10),
    "DTLZ8": (3, 5), "DTLZ9": (3, 5),          # known limitations (resistant solutions, normalization)
}

POPULATION = {3: 91, 5: 210, 10: 275}       # sizes of the reference direction sets (NSGA-III, RVEA, MOEA/D)
GENERATIONS = {3: 500, 5: 500, 10: 750}
RUNS = 30

ALGORITHMS = ["CornerTables", "NSGAIII", "RVEA", "MOEAD", "ARMOEA", "ANSGAIII", "MaOEACS"]


def budget(M):
    """Maximum number of evaluations, the same for all algorithms."""
    return POPULATION[M] * (GENERATIONS[M] + 1)


def instance_list():
    return [(p, M) for p, Ms in INSTANCES.items() for M in Ms]
