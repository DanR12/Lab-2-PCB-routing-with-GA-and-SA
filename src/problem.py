import random
from typing import Dict, List, Set, Tuple
from src.models import GridCell, NetGene, NetSpec, Obstacle


class PCBRoutingProblem:
    """
    Інженерна задача трасування та мінімізації довжини провідників
    на багатошаровій друкованій платі (Multi-Layer PCB Routing, Варіант 3).
    """

    def __init__(
        self,
        width: int,
        height: int,
        num_layers: int,
        nets: List[NetSpec],
        obstacles: List[Obstacle],
        length_weight: float = 1.0,
        via_weight: float = 3.5,
        penalty_lambda: float = 500.0,
    ) -> None:
        self.width = width
        self.height = height
        self.num_layers = num_layers
        self.nets = nets
        self.obstacles = obstacles
        self.num_nets = len(nets)
        self.length_weight = length_weight
        self.via_weight = via_weight
        self.penalty_lambda = penalty_lambda

        # Кешуємо множину заборонених комірок по шарах та координати контактів
        self.blocked_cells: Set[GridCell] = set()
        for obs in obstacles:
            layers = range(num_layers) if obs.layer == -1 else [obs.layer]
            for lyr in layers:
                for dx in range(obs.width):
                    for dy in range(obs.height):
                        self.blocked_cells.add((obs.x + dx, obs.y + dy, lyr))

        self.pin_owners: Dict[GridCell, int] = {}
        for idx, net in enumerate(nets):
            self.pin_owners[net.start] = idx
            self.pin_owners[net.end] = idx

    def random_gene(self, rng: random.Random) -> NetGene:
        """Генерує випадковий ген маршруту для одного електричного кола."""
        return NetGene(
            wp_x=rng.randint(0, self.width - 1),
            wp_y=rng.randint(0, self.height - 1),
            layer1=rng.randint(0, self.num_layers - 1),
            layer2=rng.randint(0, self.num_layers - 1),
            order_mode=rng.randint(0, 1),
        )

    def random_solution(self, rng: random.Random) -> List[NetGene]:
        """Генерує випадковий вектор рішень (хромосому) для всіх N кіл."""
        return [self.random_gene(rng) for _ in range(self.num_nets)]

    def mutate_gene(self, gene: NetGene, rng: random.Random) -> NetGene:
        """Локальна або випадкова мутація одного гена трасування."""
        op = rng.randint(0, 3)
        if op == 0:
            dx = rng.choice([-2, -1, 1, 2])
            dy = rng.choice([-2, -1, 1, 2])
            nx = max(0, min(self.width - 1, gene.wp_x + dx))
            ny = max(0, min(self.height - 1, gene.wp_y + dy))
            return NetGene(nx, ny, gene.layer1, gene.layer2, gene.order_mode)
        if op == 1:
            return NetGene(
                gene.wp_x,
                gene.wp_y,
                rng.randint(0, self.num_layers - 1),
                rng.randint(0, self.num_layers - 1),
                gene.order_mode,
            )
        if op == 2:
            return NetGene(gene.wp_x, gene.wp_y, gene.layer1, gene.layer2, 1 - gene.order_mode)
        return self.random_gene(rng)

    @staticmethod
    def _manhattan_2d(
        x1: int, y1: int, x2: int, y2: int, layer: int, order_mode: int
    ) -> List[GridCell]:
        """Будує ортогональний L-сегмент між (x1, y1) та (x2, y2) на заданому шарі."""
        cells: List[GridCell] = [(x1, y1, layer)]
        cx, cy = x1, y1

        def step_x() -> None:
            nonlocal cx
            sx = 1 if x2 > cx else -1
            while cx != x2:
                cx += sx
                cells.append((cx, cy, layer))

        def step_y() -> None:
            nonlocal cy
            sy = 1 if y2 > cy else -1
            while cy != y2:
                cy += sy
                cells.append((cx, cy, layer))

        if order_mode == 0:
            step_x()
            step_y()
        else:
            step_y()
            step_x()

        return cells

    def decode_net_route(
        self, net_idx: int, gene: NetGene
    ) -> Tuple[List[GridCell], Set[Tuple[int, int]], int]:
        """
        Декодує ген кола у послідовність комірок на шарах, множину координат
        міжшарових переходів (Vias) та обчислює кількість Via.
        """
        net = self.nets[net_idx]
        sx, sy, sl = net.start
        ex, ey, el = net.end

        vias: Set[Tuple[int, int]] = set()
        via_count = 0

        if sl != gene.layer1:
            vias.add((sx, sy))
            via_count += 1

        seg1 = self._manhattan_2d(sx, sy, gene.wp_x, gene.wp_y, gene.layer1, gene.order_mode)

        if gene.layer1 != gene.layer2:
            vias.add((gene.wp_x, gene.wp_y))
            via_count += 1

        seg2 = self._manhattan_2d(gene.wp_x, gene.wp_y, ex, ey, gene.layer2, gene.order_mode)

        if gene.layer2 != el:
            vias.add((ex, ey))
            via_count += 1

        full_cells: List[GridCell] = [net.start] + seg1 + seg2 + [net.end]
        # Усуваємо послідовні дублікати комірок
        dedup_cells: List[GridCell] = [full_cells[0]]
        for cell in full_cells[1:]:
            if cell != dedup_cells[-1]:
                dedup_cells.append(cell)

        return dedup_cells, vias, via_count

    def evaluate(self, solution: List[NetGene]) -> Tuple[float, float, int, int]:
        """
        Обчислює цільову функцію зі штрафом:
        F_penalized(X) = alpha * WireLength + beta * ViaCount + lambda * Collisions^2
        Повертає: (fitness, weighted_wire_length, total_vias, total_collisions).
        """
        weighted_length = 0.0
        total_vias = 0
        obstacle_hits = 0
        short_circuits = 0

        occupied_cells: Dict[GridCell, int] = {}
        occupied_vias: Dict[Tuple[int, int], int] = {}

        for net_idx, gene in enumerate(solution):
            net = self.nets[net_idx]
            cells, vias, via_cnt = self.decode_net_route(net_idx, gene)

            # Довжина траси = кількість переходів між сусідніми комірками
            raw_len = max(1, len(cells) - 1)
            weighted_length += net.weight * raw_len
            total_vias += via_cnt

            unique_net_cells = set(cells)
            for cell in unique_net_cells:
                # Перевірка накладання на перешкоду (крім власних контактних площадок)
                if cell in self.blocked_cells and self.pin_owners.get(cell) != net_idx:
                    obstacle_hits += 1

                # Перевірка замикання з чужим контактом або чужою трасою
                pin_owner = self.pin_owners.get(cell)
                if pin_owner is not None and pin_owner != net_idx:
                    short_circuits += 1

                prev_owner = occupied_cells.get(cell)
                if prev_owner is not None and prev_owner != net_idx:
                    short_circuits += 1
                else:
                    occupied_cells[cell] = net_idx

            for vx, vy in vias:
                prev_via_owner = occupied_vias.get((vx, vy))
                if prev_via_owner is not None and prev_via_owner != net_idx:
                    short_circuits += 1
                else:
                    occupied_vias[(vx, vy)] = net_idx

        total_collisions = obstacle_hits + short_circuits
        penalty = self.penalty_lambda * (total_collisions ** 2)
        fitness = (
            self.length_weight * weighted_length
            + self.via_weight * total_vias
            + penalty
        )
        return fitness, round(weighted_length, 2), total_vias, total_collisions

    def render_pcb_ascii(self, solution: List[NetGene]) -> str:
        """Візуалізує топологію трасування для кожного шару друкованої плати."""
        symbols = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        layers_out: List[str] = []

        for lyr in range(self.num_layers):
            grid = [["." for _ in range(self.width)] for _ in range(self.height)]
            for obs in self.obstacles:
                if obs.layer in (-1, lyr):
                    for dx in range(obs.width):
                        for dy in range(obs.height):
                            grid[obs.y + dy][obs.x + dx] = "#"

            for net_idx, gene in enumerate(solution):
                ch = symbols[net_idx % len(symbols)]
                cells, vias, _ = self.decode_net_route(net_idx, gene)
                for cx, cy, cl in cells:
                    if cl == lyr and grid[cy][cx] == ".":
                        grid[cy][cx] = ch
                for vx, vy in vias:
                    grid[vy][vx] = "V"

            for net_idx, net in enumerate(self.nets):
                ch = symbols[net_idx % len(symbols)]
                for px, py, pl in (net.start, net.end):
                    if pl == lyr:
                        grid[py][px] = ch

            lines = [f"--- Шар L{lyr} ({'Top' if lyr == 0 else 'Bottom'}) ---"]
            lines.append("   " + " ".join(f"{x:X}" for x in range(self.width)))
            for y in range(self.height - 1, -1, -1):
                lines.append(f"{y:2d} " + " ".join(grid[y]))
            layers_out.append("\n".join(lines))

        legend = ", ".join(
            f"{symbols[i]}={net.net_id}" for i, net in enumerate(self.nets)
        )
        layers_out.append(f"Легенда: {legend} | #=Перешкода, V=Міжшаровий перехід (Via)")
        return "\n\n".join(layers_out)
