from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from boonta import Timestep
from boonta.environments.environment import Environment
from boonta.environments.spaces import Space
from boonta.utils import Array, Key

LEFT, RIGHT, FORWARD = 0, 1, 2
EMPTY, WALL, GOAL = (1, 0, 0), (2, 5, 0), (8, 1, 0)
DIRECTIONS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], np.int32)
TILE = 16
_ys, _xs = (np.mgrid[:TILE, :TILE] + 0.5) / TILE
_RIGHTWARD = (_xs >= 0.12) & (np.abs(_ys - 0.5) <= 0.31 * (0.87 - _xs) / 0.75)
TRIANGLES = np.stack([np.rot90(_RIGHTWARD, -k) for k in range(4)])

LEVELS = {
    "SixteenRooms": (
        "...#..#..#...",
        ".>.......#...",
        "...#..#......",
        "#.###.##.###.",
        "...#.........",
        "......#..#...",
        "##.#.##.###.#",
        "...#.....#...",
        "...#..#......",
        ".####.##.#.##",
        "...#..#..#...",
        "......#....G.",
        "...#.....#...",
    ),
    "SixteenRooms2": (
        "...#.....#...",
        ".>....#..#...",
        "...#..#..#...",
        "####.##.###.#",
        "...#..#......",
        "......#..#...",
        "#.#####.#####",
        "...#..#..#...",
        "...#.........",
        "##.##.##.####",
        "...#..#..#...",
        "......#....G.",
        "...#..#..#...",
    ),
    "Labyrinth": (
        ".............",
        ".###########.",
        ".#.........#.",
        ".#.#######.#.",
        ".#.#.....#.#.",
        ".#.#.###.#.#.",
        ".#.#.#G#.#.#.",
        ".#.#.#.#.#.#.",
        ".#...#...#.#.",
        ".#########.#.",
        ".....#.....#.",
        "####.#.#####.",
        ">....#.......",
    ),
    "LabyrinthFlipped": (
        ".............",
        ".###########.",
        ".#.........#.",
        ".#.#######.#.",
        ".#.#.....#.#.",
        ".#.#.###.#.#.",
        ".#.#.#G#.#.#.",
        ".#.#.#.#.#.#.",
        ".#.#...#...#.",
        ".#.#########.",
        ".#.....#.....",
        ".#####.#.####",
        ".......#....<",
    ),
    "Labyrinth2": (
        ">#...........",
        ".#.#########.",
        ".#.#.......#.",
        ".#.#.#####.#.",
        ".#.#.#...#.#.",
        "...#.#.#.#.#.",
        "####.#G#.#.#.",
        "...#.###.#.#.",
        ".#.#.....#.#.",
        ".#.#######.#.",
        ".#.........#.",
        ".###########.",
        ".............",
    ),
    "StandardMaze": (
        ".....#>...#..",
        ".###.####.##.",
        ".#...........",
        ".########.###",
        "........#....",
        "######.#####.",
        "....#..#.....",
        ".##...##.####",
        "..#.#..#...#.",
        "#.#.##.###.#.",
        "#.#..#...#...",
        "#.##.###.###.",
        "...#..G#.#...",
    ),
    "StandardMaze2": (
        "...#.#....#..",
        ".#.#.####...#",
        ".#........#..",
        ".########.###",
        "...#..#.#.#.G",
        "##.#.##.#.#..",
        ">#.#....#.##.",
        ".#.##.###..#.",
        ".#..#..###.#.",
        ".##.##.#.#.#.",
        ".#...#.#.#.#.",
        ".#.#.#.#.#.#.",
        "...#...#.....",
    ),
    "StandardMaze3": (
        "...>#.#......",
        ".####.#.####.",
        ".#....#.#....",
        "...####.#.#.#",
        "##.#....#.#..",
        "...#.##.#.##.",
        ".#.#.#..#..#G",
        ".#.#.#.###.##",
        ".#...#.#.#...",
        ".###.#.#.###.",
        ".#...#.#...#.",
        ".#.###.#.#.#.",
        ".#...#...#...",
    ),
}


@struct.dataclass
class MazeLevel:
    walls: Array
    goal: Array
    agent: Array
    direction: Array


@struct.dataclass
class MazeState:
    level: MazeLevel
    agent: Array
    direction: Array
    time: Array


def parse(rows: Sequence[str], height: int = 13, width: int = 13) -> MazeLevel:
    cells = np.full((height, width), "#")
    cells[: len(rows), : len(rows[0])] = [list(row) for row in rows]
    (goal_y,), (goal_x,) = np.nonzero(cells == "G")
    (agent_y,), (agent_x,) = np.nonzero(np.isin(cells, list("><v^")))
    direction = ">v<^".index(cells[agent_y, agent_x])
    return MazeLevel(
        walls=jnp.asarray(cells == "#"),
        goal=jnp.array([goal_x, goal_y], jnp.int32),
        agent=jnp.array([agent_x, agent_y], jnp.int32),
        direction=jnp.int32(direction),
    )


def generator(
    height: int = 13, width: int = 13, n_walls: int = 25
) -> Callable[[Key], MazeLevel]:
    def generate(key: Key) -> MazeLevel:
        wall_key, agent_key, direction_key, goal_key = jax.random.split(key, 4)
        num_cells = height * width
        spots = jax.random.randint(wall_key, (n_walls,), 0, num_cells)
        walls = jnp.zeros(num_cells, bool).at[spots].set(True)
        agent = jax.random.choice(agent_key, num_cells, p=~walls)
        goal = jax.random.choice(goal_key, num_cells, p=~walls.at[agent].set(True))
        return MazeLevel(
            walls=walls.reshape(height, width),
            goal=jnp.array([goal % width, goal // width], jnp.int32),
            agent=jnp.array([agent % width, agent // width], jnp.int32),
            direction=jax.random.randint(direction_key, (), 0, 4),
        )

    return generate


class Maze(Environment):
    def __init__(
        self,
        height: int = 13,
        width: int = 13,
        n_walls: int = 25,
        view_size: int = 5,
        max_steps: int = 250,
        levels: Sequence[str] | None = None,
    ):
        self.height = height
        self.width = width
        self.view_size = view_size
        self.max_steps = max_steps
        self.generate = generator(height, width, n_walls)
        if levels:
            stacked = jax.tree.map(
                lambda *leaves: jnp.stack(leaves),
                *(parse(LEVELS[name], height, width) for name in levels),
            )
            self.generate = lambda key: jax.tree.map(
                lambda leaf: leaf[jax.random.randint(key, (), 0, len(levels))],
                stacked,
            )

    def observation_space(self) -> dict[str, Space]:
        return {
            "image": Space((self.view_size, self.view_size, 3), jnp.float32, 0.0, 1.0),
            "agent_dir": Space((), jnp.int32, 0, 3),
        }

    def action_space(self) -> Space:
        return Space((), jnp.int32, 0, 6)

    def time_limit(self) -> int:
        return self.max_steps

    def start(self, level: MazeLevel) -> MazeState:
        return MazeState(level, level.agent, level.direction, jnp.int32(0))

    def observe(self, state: MazeState) -> dict[str, Array]:
        padding = self.view_size - 1
        walls = jnp.pad(state.level.walls, padding, constant_values=True)
        cells = jnp.where(walls[..., None], jnp.uint8(WALL), jnp.uint8(EMPTY))
        goal_x, goal_y = state.level.goal + padding
        cells = cells.at[goal_y, goal_x].set(jnp.uint8(GOAL))
        forward = jnp.asarray(DIRECTIONS)[state.direction]
        side = (forward == 0) * (self.view_size // 2)
        corners = jnp.stack(
            [
                state.agent,
                state.agent + forward * (self.view_size - 1),
                state.agent + side,
                state.agent - side,
            ]
        )
        x, y = corners.min(axis=0) + padding
        view = jax.lax.dynamic_slice(
            cells, (y, x, 0), (self.view_size, self.view_size, 3)
        )
        view = jnp.stack([jnp.rot90(view, k) for k in (1, 2, 3, 4)])[state.direction]
        return {
            "image": view.transpose(1, 0, 2).astype(jnp.float32) / 10.0,
            "agent_dir": state.direction,
        }

    def init(self, key: Key) -> tuple[MazeState, Timestep]:
        state = self.start(self.generate(key))
        return state, Timestep(
            obs=self.observe(state),
            reward=jnp.float32(0.0),
            terminated=jnp.bool_(True),
            truncated=jnp.bool_(False),
        )

    def step(
        self, key: Key, state: MazeState, action: Array
    ) -> tuple[MazeState, Timestep]:
        forward = jnp.asarray(DIRECTIONS)[state.direction]
        ahead = jnp.clip(
            state.agent + (action == FORWARD) * forward,
            0,
            jnp.array([self.width - 1, self.height - 1]),
        )
        ahead_x, ahead_y = ahead
        reached = jnp.all(ahead == state.level.goal)
        blocked = state.level.walls[ahead_y, ahead_x] | reached
        time = state.time + 1
        state = state.replace(
            agent=jnp.where(blocked, state.agent, ahead),
            direction=(state.direction + (action == RIGHT) - (action == LEFT)) % 4,
            time=time,
        )
        return state, Timestep(
            obs=self.observe(state),
            reward=jnp.where(reached, 1.0 - 0.9 * time / self.max_steps, 0.0).astype(
                jnp.float32
            ),
            terminated=reached,
            truncated=(time >= self.max_steps) & ~reached,
        )

    def update(
        self, state: MazeState, key: Key, theta: MazeLevel = None, **kwargs
    ) -> MazeState:
        if theta is None:
            return state
        return self.start(theta)

    def render(self, state: MazeState) -> Array:
        state = getattr(state, "unwrapped", state)
        cells = jnp.where(
            state.level.walls[..., None], jnp.uint8(100), jnp.zeros(3, jnp.uint8)
        )
        goal_x, goal_y = state.level.goal
        cells = cells.at[goal_y, goal_x].set(jnp.array([0, 255, 0], jnp.uint8))
        frame = jnp.repeat(jnp.repeat(cells, TILE, axis=0), TILE, axis=1)
        agent = jnp.where(
            jnp.asarray(TRIANGLES)[state.direction][..., None],
            jnp.array([255, 0, 0], jnp.uint8),
            jnp.zeros(3, jnp.uint8),
        )
        agent_x, agent_y = state.agent
        return jax.lax.dynamic_update_slice(
            frame, agent, (agent_y * TILE, agent_x * TILE, 0)
        )
