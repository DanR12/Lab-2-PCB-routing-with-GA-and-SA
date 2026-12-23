from pathlib import Path
import pandas as pd
from src.ga_solver import GeneticAlgorithmSolver
from src.models import NetSpec, Obstacle
from src.problem import PCBRoutingProblem
from src.sa_solver import SimulatedAnnealingSolver

try:
    import yaml
except ImportError:
    yaml = None


def _parse_simple_yaml(text: str) -> dict:
    """Резервний парсер YAML на випадок відсутності бібліотеки PyYAML."""
    result: dict = {}
    stack: list[tuple[int, dict]] = [(-1, result)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val = line.strip().partition(":")
        val = val.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val:
            new_dict: dict = {}
            parent[key] = new_dict
            stack.append((indent, new_dict))
        else:
            if val.isdigit():
                parent[key] = int(val)
            else:
                try:
                    parent[key] = float(val)
                except ValueError:
                    parent[key] = val.strip('"').strip("'")
    return result


def load_config(base_dir: Path) -> dict:
    """Завантажує конфігураційні параметри плати та метаевристик."""
    with open(base_dir / "config" / "config.yaml", "r", encoding="utf-8") as cfg_file:
        raw = cfg_file.read()
        return yaml.safe_load(raw) if yaml is not None else _parse_simple_yaml(raw)


def build_pcb_benchmark(cfg: dict) -> PCBRoutingProblem:
    """Формує модель двошарової друкованої плати 12x12 із 8 електричними ланцюгами."""
    obstacles = [
        Obstacle(name="MCU_PACKAGE", x=4, y=4, width=4, height=4, layer=0),
        Obstacle(name="DC_DC_COIL",  x=1, y=7, width=3, height=3, layer=0),
        Obstacle(name="FLASH_IC",    x=8, y=2, width=3, height=3, layer=1),
        Obstacle(name="MOUNT_HOLE",  x=5, y=9, width=2, height=2, layer=-1),
    ]

    nets = [
        NetSpec(net_id="NET_CLK",  start=(3, 5, 0), end=(9, 6, 0),  weight=1.5),
        NetSpec(net_id="NET_MOSI", start=(3, 6, 0), end=(8, 8, 0),  weight=1.2),
        NetSpec(net_id="NET_MISO", start=(5, 3, 0), end=(9, 5, 1),  weight=1.2),
        NetSpec(net_id="NET_SCK",  start=(6, 3, 0), end=(10, 7, 0), weight=1.2),
        NetSpec(net_id="NET_CS0",  start=(7, 3, 0), end=(7, 9, 1),  weight=1.0),
        NetSpec(net_id="NET_VCC",  start=(0, 8, 0), end=(10, 1, 0), weight=1.4),
        NetSpec(net_id="NET_GND",  start=(1, 2, 0), end=(11, 9, 1), weight=1.3),
        NetSpec(net_id="NET_IRQ",  start=(2, 4, 0), end=(8, 10, 0), weight=1.0),
    ]

    return PCBRoutingProblem(
        width=cfg["pcb"]["width"],
        height=cfg["pcb"]["height"],
        num_layers=cfg["pcb"]["num_layers"],
        nets=nets,
        obstacles=obstacles,
        length_weight=cfg["objective"]["length_weight"],
        via_weight=cfg["objective"]["via_weight"],
        penalty_lambda=cfg["objective"]["penalty_lambda"],
    )


def main() -> None:
    print("=" * 98)
    print("  ЛАБОРАТОРНА РОБОТА №2 (ВАРІАНТ 3): ОПТИМІЗАЦІЯ ТРАСУВАННЯ НА БАГАТОШАРОВІЙ PCB")
    print("=" * 98 + "\n")

    base_dir = Path(__file__).resolve().parent
    cfg = load_config(base_dir)
    problem = build_pcb_benchmark(cfg)

    ga_cfg = cfg["ga"]
    sa_cfg = cfg["sa"]

    ga_solver = GeneticAlgorithmSolver(
        problem=problem,
        pop_size=ga_cfg["pop_size"],
        generations=ga_cfg["generations"],
        crossover_prob=ga_cfg["crossover_prob"],
        mutation_prob=ga_cfg["mutation_prob"],
        tournament_size=ga_cfg["tournament_size"],
        elitism_count=ga_cfg["elitism_count"],
        seed=ga_cfg["seed"],
    )
    sa_solver = SimulatedAnnealingSolver(
        problem=problem,
        initial_temp=sa_cfg["initial_temp"],
        min_temp=sa_cfg["min_temp"],
        cooling_rate=sa_cfg["cooling_rate"],
        steps_per_temp=sa_cfg["steps_per_temp"],
        seed=sa_cfg["seed"],
    )

    res_ga = ga_solver.solve()
    res_sa = sa_solver.solve()
    results = [res_ga, res_sa]

    df = pd.DataFrame([r.__dict__ for r in results])
    df_display = df[
        [
            "algorithm",
            "best_fitness",
            "wire_length",
            "via_count",
            "collisions",
            "iterations_to_best",
            "execution_time_ms",
            "peak_memory_kb",
        ]
    ].copy()
    df_display.columns = [
        "Алгоритм",
        "Best Fitness F(X)",
        "Довжина трас",
        "К-сть Via",
        "Перетини",
        "Ітерація збіжності",
        "Час (мс)",
        "Пам'ять (КБ)",
    ]
    print(df_display.to_string(index=False))

    best_overall = min(results, key=lambda r: r.best_fitness)
    print("\n" + "-" * 98)
    print(f"НАЙКРАЩА ТОПОЛОГІЯ ТРАСУВАННЯ ({best_overall.algorithm}, F(X) = {best_overall.best_fitness}):")
    print("-" * 98)
    print(problem.render_pcb_ascii(best_overall.best_solution))


if __name__ == "__main__":
    main()
