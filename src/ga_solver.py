import random
import time
import tracemalloc
from typing import List, Tuple
from src.models import MetaheuristicResult, NetGene
from src.problem import PCBRoutingProblem


class GeneticAlgorithmSolver:
    """
    Генетичний алгоритм (Genetic Algorithm — GA) для оптимізації
    трасування багатошарової друкованої плати.
    """

    def __init__(
        self,
        problem: PCBRoutingProblem,
        pop_size: int = 80,
        generations: int = 200,
        crossover_prob: float = 0.85,
        mutation_prob: float = 0.18,
        tournament_size: int = 3,
        elitism_count: int = 2,
        seed: int = 42,
    ) -> None:
        self.problem = problem
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        self.elitism_count = elitism_count
        self.seed = seed

    def _tournament_select(
        self,
        population: List[List[NetGene]],
        evals: List[Tuple[float, float, int, int]],
        rng: random.Random,
    ) -> List[NetGene]:
        candidates = rng.sample(range(self.pop_size), self.tournament_size)
        winner_idx = min(candidates, key=lambda idx: evals[idx][0])
        return population[winner_idx]

    def _uniform_crossover(
        self, p1: List[NetGene], p2: List[NetGene], rng: random.Random
    ) -> Tuple[List[NetGene], List[NetGene]]:
        c1: List[NetGene] = []
        c2: List[NetGene] = []
        for g1, g2 in zip(p1, p2):
            if rng.random() < 0.5:
                c1.append(g1)
                c2.append(g2)
            else:
                c1.append(g2)
                c2.append(g1)
        return c1, c2

    def solve(self) -> MetaheuristicResult:
        tracemalloc.start()
        start_time = time.perf_counter()
        rng = random.Random(self.seed)

        try:
            population = [
                self.problem.random_solution(rng) for _ in range(self.pop_size)
            ]
            best_solution: List[NetGene] = list(population[0])
            best_fitness = float("inf")
            best_length = 0.0
            best_vias = 0
            best_collisions = 0
            best_gen = 0
            convergence_history: List[float] = []

            for gen in range(1, self.generations + 1):
                evals = [self.problem.evaluate(ind) for ind in population]

                for idx, (fit, w_len, vias, colls) in enumerate(evals):
                    if fit < best_fitness:
                        best_fitness = fit
                        best_length = w_len
                        best_vias = vias
                        best_collisions = colls
                        best_solution = list(population[idx])
                        best_gen = gen

                convergence_history.append(round(best_fitness, 2))

                # Елітизм: переносимо найкращі хромосоми без змін
                ranked_indices = sorted(range(self.pop_size), key=lambda i: evals[i][0])
                next_population: List[List[NetGene]] = [
                    list(population[i]) for i in ranked_indices[: self.elitism_count]
                ]

                while len(next_population) < self.pop_size:
                    p1 = self._tournament_select(population, evals, rng)
                    p2 = self._tournament_select(population, evals, rng)

                    if rng.random() < self.crossover_prob:
                        c1, c2 = self._uniform_crossover(p1, p2, rng)
                    else:
                        c1, c2 = list(p1), list(p2)

                    for child in (c1, c2):
                        if len(next_population) >= self.pop_size:
                            break
                        for g_idx in range(self.problem.num_nets):
                            if rng.random() < self.mutation_prob:
                                child[g_idx] = self.problem.mutate_gene(child[g_idx], rng)
                        next_population.append(child)

                population = next_population

            exec_time_ms = (time.perf_counter() - start_time) * 1000.0
            _, peak_mem = tracemalloc.get_traced_memory()

            return MetaheuristicResult(
                algorithm="Genetic Algorithm (GA)",
                best_fitness=round(best_fitness, 2),
                wire_length=best_length,
                via_count=best_vias,
                collisions=best_collisions,
                iterations_to_best=best_gen,
                total_iterations=self.generations,
                execution_time_ms=round(exec_time_ms, 3),
                peak_memory_kb=round(peak_mem / 1024.0, 2),
                best_solution=best_solution,
                convergence_history=convergence_history,
            )
        finally:
            tracemalloc.stop()
