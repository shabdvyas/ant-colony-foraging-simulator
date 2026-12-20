#!/usr/bin/env python3
"""
Ant Colony Foraging Simulator
=============================
An agent-based simulation of ant foraging: scouts wander, finders lay
pheromone trails, followers reinforce the shortest path, and the colony
grows as food comes home. Watch trails emerge from simple local rules.

Author: Shabd Vyas — AI Engineer (https://shabdvyas.in)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

GRID = 24
EVAPORATION = 0.96      # pheromone retained per tick
DEPOSIT = 1.0


@dataclass
class FoodSource:
    x: int
    y: int
    amount: int
    name: str


@dataclass
class Ant:
    x: int
    y: int
    carrying: bool = False
    trips: int = 0
    age: int = 0


@dataclass
class Colony:
    nest: tuple[int, int] = (2, GRID // 2)
    food_stored: int = 0
    ants: list[Ant] = field(default_factory=list)
    births: int = 0

    def status(self) -> str:
        carriers = sum(1 for a in self.ants if a.carrying)
        return (f"ants {len(self.ants)} ({carriers} carrying food) | "
                f"food stored {self.food_stored} | births {self.births}")


class Simulation:
    def __init__(self, seed: int = 17, start_ants: int = 26) -> None:
        self.rng = random.Random(seed)
        self.colony = Colony()
        self.colony.ants = [Ant(*self.colony.nest) for _ in range(start_ants)]
        self.foods = [
            FoodSource(GRID - 3, 4, 60, "Sugar pile"),
            FoodSource(GRID - 5, GRID - 4, 90, "Fallen mango"),
            FoodSource(GRID // 2, 2, 40, "Crumbs"),
        ]
        self.pheromone: dict[tuple[int, int], float] = {}
        self.tick = 0

    # -- helpers ----------------------------------------------------------
    def neighbours(self, x: int, y: int) -> list[tuple[int, int]]:
        cells = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < GRID and 0 <= ny < GRID:
                    cells.append((nx, ny))
        return cells

    def food_at(self, x: int, y: int) -> FoodSource | None:
        for food in self.foods:
            if food.amount > 0 and abs(food.x - x) <= 1 and abs(food.y - y) <= 1:
                return food
        return None

    def choose_step(self, ant: Ant) -> tuple[int, int]:
        """Weighted random walk: pheromone attracts, nest/food pulls home."""
        options = self.neighbours(ant.x, ant.y)
        weights = []
        for cell in options:
            weight = 1.0 + 14.0 * self.pheromone.get(cell, 0.0)
            if ant.carrying:  # head home: strongly prefer steps toward nest
                dist = abs(cell[0] - self.colony.nest[0]) + abs(cell[1] - self.colony.nest[1])
                home_dist = (abs(ant.x - self.colony.nest[0])
                             + abs(ant.y - self.colony.nest[1]))
                weight *= 9.0 if dist < home_dist else 0.25 if dist > home_dist else 1.5
            else:             # explore outward
                weight *= 1.0 + cell[0] * 0.06
            weights.append(weight)
        return self.rng.choices(options, weights=weights, k=1)[0]

    def step_ant(self, ant: Ant) -> None:
        ant.age += 1
        ant.x, ant.y = self.choose_step(ant)
        if ant.carrying:
            # Lay pheromone on the way home — this builds the trail.
            cell = (ant.x, ant.y)
            self.pheromone[cell] = self.pheromone.get(cell, 0.0) + DEPOSIT
            if (ant.x, ant.y) == self.colony.nest:
                ant.carrying = False
                ant.trips += 1
                self.colony.food_stored += 1
        else:
            food = self.food_at(ant.x, ant.y)
            if food:
                food.amount -= 1
                ant.carrying = True

    def evaporate(self) -> None:
        self.pheromone = {cell: value * EVAPORATION
                          for cell, value in self.pheromone.items()
                          if value * EVAPORATION > 0.02}

    def grow_colony(self) -> None:
        """Stored food converts into new worker ants."""
        while self.colony.food_stored >= 12 and len(self.colony.ants) < 90:
            self.colony.food_stored -= 12
            self.colony.ants.append(Ant(*self.colony.nest))
            self.colony.births += 1

    def render(self) -> str:
        ant_cells = {(a.x, a.y) for a in self.colony.ants}
        rows = []
        for y in range(GRID):
            row = []
            for x in range(GRID):
                cell = (x, y)
                if cell == self.colony.nest:
                    row.append("🏠")
                elif any(f.amount > 0 and (f.x, f.y) == cell for f in self.foods):
                    row.append("🍬")
                elif cell in ant_cells:
                    row.append("🐜")
                elif self.pheromone.get(cell, 0) > 0.6:
                    row.append("··")
                elif self.pheromone.get(cell, 0) > 0.15:
                    row.append("· ")
                else:
                    row.append("  ")
            rows.append("".join(row))
        return "\n".join(rows)

    def run(self, ticks: int = 220) -> None:
        print("=" * 64)
        print("ANT COLONY FORAGING SIMULATOR")
        print("🏠 nest   🍬 food   🐜 ant   · pheromone trail")
        for food in self.foods:
            print(f"  {food.name}: ({food.x}, {food.y}), {food.amount} units")
        print("=" * 64)
        for self.tick in range(1, ticks + 1):
            for ant in self.colony.ants:
                self.step_ant(ant)
            self.evaporate()
            self.grow_colony()
            if self.tick % 55 == 0:
                print(f"\n--- Tick {self.tick} --- {self.colony.status()}")
                print(self.render())
                for food in self.foods:
                    print(f"  {food.name}: {food.amount} units left")
            if all(f.amount == 0 for f in self.foods) and \
                    not any(a.carrying for a in self.colony.ants):
                print(f"\nAll food harvested by tick {self.tick}!")
                break
        best = max(self.colony.ants, key=lambda a: a.trips, default=None)
        print("\n" + "=" * 64)
        print(f"FINAL: {self.colony.status()}")
        print(f"Pheromone trail cells active: {len(self.pheromone)}")
        if best:
            print(f"Hardest worker: {best.trips} completed food trips")


def main() -> None:
    Simulation(seed=17).run()


if __name__ == "__main__":
    main()
