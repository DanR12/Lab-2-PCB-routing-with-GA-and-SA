import math
import random
import time
import tracemalloc
from typing import List
from src.models import MetaheuristicResult, NetGene
from src.problem import PCBRoutingProblem


class SimulatedAnnealingSolver:
    """
    Алгоритм імітації відпалу (Simulated Annealing — SA) для оптимізації
    трасування багатошарової друкованої плати.
    """

    def __init__(
        self,
        problem: PCBRoutingProblem,
        initial_temp: float = 250.0,
        min_temp: float = 0.05,
        cooling_rate: float = 0.96,
        steps_per_temp: int = 30,
        seed: int = 42,
    ) -> None:
        self.problem = problem
        self.initial_temp = initial_temp
        self.min_temp = min_temp
        self.cooling_rate = cooling_rate
        self.steps_per_temp = steps_per_temp
        self.seed = seed

    def solve(self) -> MetaheuristicResult:
        tracemalloc.start()
        start_time = time.perf_counter()
        rng = random.Random(self.seed)

        try:
            current: List[NetGene] = self.problem.random_solution(rng)
            curr_fit, curr_len, curr_vias, curr_colls = self.problem.evaluate(current)

            best_solution: List[NetGene] = list(current)
            best_fitness = curr_fit
            best_length = curr_len
            best_vias = curr_vias
            best_collisions = curr_colls

            temp = self.initial_temp
            iteration = 0
            best_iter = 0
            convergence_history: List[float] = []

            while temp > self.min_temp:
                for _ in range(self.steps_per_temp):
                    iteration += 1
                    neighbor = list(current)
                    net_idx = rng.randint(0, self.problem.num_nets - 1)
                    neighbor[net_idx] = self.problem.mutate_gene(neighbor[net_idx], rng)

                    neigh_fit, neigh_len, neigh_vias, neigh_colls = self.problem.evaluate(
                        neighbor
                    )
                    delta = neigh_fit - curr_fit

                    # Критерій Метрополіса
                    if delta < 0.0 or rng.random() < math.exp(-delta / temp):
                        current = neighbor
                        curr_fit, curr_len, curr_vias, curr_colls = (
                            neigh_fit,
                            neigh_len,
                            neigh_vias,
                            neigh_colls,
                        )
                        if curr_fit < best_fitness:
                            best_fitness = curr_fit
                            best_length = curr_len
                            best_vias = curr_vias
                            best_collisions = curr_colls
                            best_solution = list(current)
                            best_iter = iteration

                convergence_history.append(round(best_fitness, 2))
                temp *= self.cooling_rate

            exec_time_ms = (time.perf_counter() - start_time) * 1000.0
            _, peak_mem = tracemalloc.get_traced_memory()

            return MetaheuristicResult(
                algorithm="Simulated Annealing (SA)",
                best_fitness=round(best_fitness, 2),
                wire_length=best_length,
                via_count=best_vias,
                collisions=best_collisions,
                iterations_to_best=best_iter,
                total_iterations=iteration,
                execution_time_ms=round(exec_time_ms, 3),
                peak_memory_kb=round(peak_mem / 1024.0, 2),
                best_solution=best_solution,
                convergence_history=convergence_history,
            )
        finally:
            tracemalloc.stop()
