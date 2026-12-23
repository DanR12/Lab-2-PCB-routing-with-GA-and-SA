from dataclasses import dataclass, field
from typing import List, Tuple


GridCell = Tuple[int, int, int]  # (x, y, layer)


@dataclass(frozen=True)
class Obstacle:
    """Зона заборони або корпус SMD-компонента на певному шарі плати."""
    name: str
    x: int
    y: int
    width: int
    height: int
    layer: int  # -1 означає наскрізний отвір / заборону на всіх шарах


@dataclass(frozen=True)
class NetSpec:
    """Специфікація електричного ланцюга (net) для трасування на PCB."""
    net_id: str
    start: GridCell
    end: GridCell
    weight: float = 1.0


@dataclass(frozen=True)
class NetGene:
    """Ген одного електричного кола у хромосомі / стані розв'язку."""
    wp_x: int
    wp_y: int
    layer1: int
    layer2: int
    order_mode: int  # 0: X -> Y, 1: Y -> X


@dataclass
class MetaheuristicResult:
    """Метрики ефективності виконання метаевристичного алгоритму."""
    algorithm: str
    best_fitness: float
    wire_length: float
    via_count: int
    collisions: int
    iterations_to_best: int
    total_iterations: int
    execution_time_ms: float
    peak_memory_kb: float
    best_solution: List[NetGene] = field(default_factory=list)
    convergence_history: List[float] = field(default_factory=list)
