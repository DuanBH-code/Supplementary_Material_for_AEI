from __future__ import annotations

import heapq
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:  # Optional acceleration for nearest road-node queries.
    from scipy.spatial import cKDTree as _cKDTree
except Exception:  # pragma: no cover - scipy is an optional speedup only.
    _cKDTree = None

Position = Tuple[float, float]
RoadNode = int


UNIT_TYPE_ORDER = ("drone", "search", "rescue", "medical", "clearance")
TYPE_ALIASES = {"bot": "search"}
TYPE_TO_INDEX = {
    "drone": 0,
    "search": 1,
    "bot": 1,
    "rescue": 2,
    "medical": 3,
    "clearance": 4,
}
NUM_UNIT_STATES = 5
UNIT_OBS_DIM = 17
BUILDING_OBS_DIM = 18
ROAD_OBS_DIM = 10
GLOBAL_OBS_DIM = 8
RESOURCE_OBS_DIM = len(UNIT_TYPE_ORDER)
BUILDING_TYPE_TO_INDEX = {
    "unknown": 0,
    "yes": 1,
    "residential": 2,
    "apartments": 3,
    "dormitory": 4,
    "school": 5,
    "university": 6,
    "college": 6,
    "hospital": 7,
    "commercial": 8,
    "retail": 8,
    "office": 9,
    "industrial": 10,
    "garage": 11,
}
ROAD_TYPE_TO_INDEX = {
    "unknown": 0,
    "motorway": 1,
    "trunk": 2,
    "primary": 3,
    "secondary": 4,
    "tertiary": 5,
    "residential": 6,
    "service": 7,
    "unclassified": 8,
    "road": 8,
}


_STATIC_OSM_CACHE: Dict[Tuple[Any, ...], "OSMStaticScene"] = {}
DEFAULT_OSM_CACHE_DIR = Path("cache")
DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_NAME = "hit_first_campus_2km_osm"
DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME = f"{DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_NAME}_scenario.json"
DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILE = (
    DEFAULT_OSM_CACHE_DIR / DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME
)
DEFAULT_SCENARIO_MODE = DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_NAME
LEGACY_DEFAULT_SCENARIO_ALIASES = {"osm_json", "json"}
ENV_ID = "QuakeRescue-v0"
DEFAULT_HIT_FIRST_CAMPUS_LAT = 45.745171
DEFAULT_HIT_FIRST_CAMPUS_LON = 126.625671
DEFAULT_HIT_FIRST_CAMPUS_BBOX_SIZE_M = 2000.0


class SurvivorState(Enum):
    DEAD = auto()
    RESCUED = auto()
    RESCUABLE = auto()


class UnitState(Enum):
    IDLE = auto()
    MOVING = auto()
    WORKING = auto()
    RESTING = auto()
    RECHARGING = auto()


@dataclass
class EnvConfig:
    """Configuration for the fixed HIT first-campus OSM quake-rescue scenario.

    The default map is a 2 km x 2 km OpenStreetMap bounding box around
    Harbin Institute of Technology's first campus. The environment always
    reads the cached JSON version of that scenario from
    ``hit_first_campus_2km_osm_scenario.json``.
    """

    seed: int = 0

    # Single supported scenario. Legacy "osm_json"/"json" values are accepted
    # and normalized for old configs, but no other map source is used.
    scenario_mode: str = DEFAULT_SCENARIO_MODE
    scenario_file: Optional[str] = str(DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILE)

    # Coordinates in the cached HIT scenario JSON are already local meters, so
    # the default scale is 1.0.
    coordinate_scale_m: float = 1.0

    # Legacy sizing fields are kept for config compatibility; the fixed HIT
    # scenario takes buildings, road nodes, and road segments from the JSON.
    synthetic_grid_size: int = 14
    building_target_count: int = 36

    # Spatial metadata for the fixed HIT first-campus scenario.
    osm_center_lat: float = DEFAULT_HIT_FIRST_CAMPUS_LAT
    osm_center_lon: float = DEFAULT_HIT_FIRST_CAMPUS_LON
    osm_bbox_size_m: float = DEFAULT_HIT_FIRST_CAMPUS_BBOX_SIZE_M
    osm_network_type: str = "drive_service"
    osm_building_tags: Dict[str, Any] = field(default_factory=lambda: {"building": True})
    osm_cache_dir: Optional[str] = str(DEFAULT_OSM_CACHE_DIR)

    # Road observation tensor sizing only. This does not create or cap source
    # road nodes or road segments; the full source road network is loaded and
    # only the observation view is padded/truncated.
    max_road_segments_observed: int = 160

    # Episode scale.
    # Upper bound for generated trapped survivors; actual episode count is
    # derived from occupancy and damage and may be lower in mild scenarios.
    # Tuned down from 1000 into the "tension" regime (demand ~= capacity) so
    # that scheduling/coordination decisions move the achievable rescue ratio
    # (target optimal ratio ~0.6-0.85) instead of being swamped by saturation.
    survivor_count: int = 100
    # `search` is the deliberate scarce bottleneck so a dynamic scan/search/
    # rescue mix is required (a static-priority greedy cannot rebalance it).
    # The pool was scaled down proportionally with survivor_count to keep the
    # demand/capacity tension regime (~survivors per unit) while shrinking the
    # per-step cost: max_units drives the number of Dijkstra calls per step and
    # the action-space / node-distance-matrix size. `search` and `clearance`
    # are intentionally kept scarce (the EDF-deadline and clearance-gated
    # long-horizon structure is what keeps a greedy heuristic suboptimal).
    resource_pool: Dict[str, int] = field(
        default_factory=lambda: {
            "drone": 3,
            "search": 2,
            "rescue": 4,
            "medical": 1,
            "clearance": 2,
        }
    )
    # Compressed episode clock. The simulator advances in abstract time units,
    # not wall-clock seconds. Defaults map 240 decision steps to 72 real hours:
    # 1 env.step = delta_time = 1 sim unit = 0.3 real hours = 18 real minutes.
    max_time: float = 240.0
    delta_time: float = 1.0
    episode_real_hours: float = 72.0
    unreachable_cost: float = 1e6

    # Spatial filtering and observation scaling.
    min_building_area_m2: float = 40.0
    building_area_norm_m2: float = 5000.0
    population_norm: float = 250.0
    arrival_threshold_m: float = 25.0

    # Effective movement in meters per compressed simulation time unit.
    drone_moving_speed: float = 1800.0
    bot_moving_speed: float = 450.0
    rescue_moving_speed: float = 650.0

    # Work rates per compressed simulation time unit. The `_s` suffix is kept
    # for config compatibility; these values are not per-second rates here.
    drone_scan_rate_m2_s: float = 900.0
    bot_search_rate_m2_s: float = 220.0
    rescue_rate: float = 0.15

    # Battery, fatigue, and survival rates per compressed simulation time unit.
    battery_drain_rate_for_type: Dict[str, float] = field(
        default_factory=lambda: {"drone": 2.2, "search": 1.6, "bot": 1.6}
    )
    battery_recharge_rate: float = 28.0
    fatigue_increase_rate: float = 0.025
    fatigue_recovery_rate: float = 0.25

    # Disaster generation.
    disaster_scenario: str = "medium"  # "mild", "medium", "severe", "extreme", or "random"
    base_intensity: float = 0.78
    epicenter_jitter_ratio: float = 0.18
    # Lowered from 0.25 so most survivors must be actively found first, turning
    # the scan/search vs. rescue allocation into a real explore/exploit tradeoff.
    initial_discovered_ratio: float = 0.05
    # Raised from 0.015 (with stronger building->road damage coupling below) so
    # a meaningful set of high-value buildings is gated behind clearance. This
    # creates a long-horizon "invest early in clearance to unlock rescues"
    # decision that myopic greedy systematically under-prioritizes.
    road_closed_chance: float = 0.08
    road_critical_threshold: float = 0.72
    # Heterogeneous "golden hour" deadlines: severe casualties die fast, mild
    # ones essentially survive. Turns rescue ordering into an EDF-style
    # scheduling problem where distance-dominated greedy is provably suboptimal.
    survivor_decay_severe: float = 0.012
    survivor_decay_moderate: float = 0.002
    survivor_decay_mild: float = 0.0002

    # Objective reward weights (the task definition / MDP reward).
    #
    # The environment only emits the *ground-truth outcome* reward: how many
    # survivors were rescued, how many died, and a terminal bonus on the final
    # rescue/alive ratio. These three terms define "what success means" and are
    # an intrinsic part of the MDP, so they stay in the environment.
    #
    # All auxiliary *reward shaping* (process rewards for scan/search/discovery/
    # triage/clearance, invalid-assignment / travel / step penalties, working
    # bonus, urgency bonuses, ...) has been moved OUT of the environment into
    # ``scripts.rl.RewardShaperConfig`` / ``RewardShapingWrapper``. Shaping is a
    # training-time RL design choice that the optimization agent is allowed to
    # tune; the environment must stay a stable simulator that only reports facts.
    # See ``step()`` which now exposes per-step factual deltas under
    # ``info["step_facts"]`` for an external shaper to consume.
    reward_per_rescue: float = 14.0
    reward_per_death: float = -3.0
    reward_terminal_scale: float = 24.0

    normalize_observations: bool = True
    # Default distance observation keeps the matrix shape but only fills the
    # unit-to-building block consumed by the policy, filters, and heuristics.
    # Set full_distance_observations=True, or legacy fast_observations=False,
    # only when an experiment explicitly needs every building/unit pair.
    full_distance_observations: bool = False
    fast_observations: bool = True

    @property
    def real_hours_per_sim_time_unit(self) -> float:
        return float(self.episode_real_hours) / max(float(self.max_time), 1e-9)

    @property
    def real_hours_per_step(self) -> float:
        return self.real_hours_per_sim_time_unit * float(self.delta_time)

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict suitable for experiment configs and logging."""

        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnvConfig":
        # Tolerate unknown / legacy keys (e.g. reward-shaping weights that used
        # to live here before they were moved into scripts.rl.RewardShaperConfig)
        # so that older serialized configs keep loading.
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data).items() if k in valid})

    def __post_init__(self):
        mode = self.scenario_mode.strip().lower()
        if mode in LEGACY_DEFAULT_SCENARIO_ALIASES:
            mode = DEFAULT_SCENARIO_MODE
        if mode != DEFAULT_SCENARIO_MODE:
            raise ValueError(
                f"scenario_mode is fixed to {DEFAULT_SCENARIO_MODE!r}; "
                "only the 2 km x 2 km HIT first-campus OSM scenario is supported."
            )
        self.scenario_mode = DEFAULT_SCENARIO_MODE
        if float(self.max_time) <= 0.0:
            raise ValueError("max_time must be positive.")
        if float(self.delta_time) <= 0.0:
            raise ValueError("delta_time must be positive.")
        if float(self.episode_real_hours) <= 0.0:
            raise ValueError("episode_real_hours must be positive.")
        if not self.osm_cache_dir:
            self.osm_cache_dir = str(DEFAULT_OSM_CACHE_DIR)
        cache_scenario_path = (
            Path(self.osm_cache_dir or DEFAULT_OSM_CACHE_DIR).expanduser()
            / DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME
        )
        default_scenario_path = DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILE.expanduser()
        if not self.scenario_file:
            scenario_path = cache_scenario_path
        else:
            scenario_path = Path(self.scenario_file).expanduser()
            if scenario_path.resolve(strict=False) == default_scenario_path.resolve(strict=False):
                scenario_path = cache_scenario_path
            if scenario_path.resolve(strict=False) != cache_scenario_path.resolve(strict=False):
                raise ValueError(
                    "scenario_file is fixed to "
                    f"{str(cache_scenario_path)!r}; "
                    "other scenario JSON files are not supported."
                )
        self.scenario_file = str(scenario_path)
        if int(self.max_road_segments_observed) <= 0:
            raise ValueError("max_road_segments_observed must be positive.")
        if int(self.building_target_count) <= 0:
            raise ValueError("building_target_count must be positive.")
        self.full_distance_observations = bool(
            self.full_distance_observations or not bool(self.fast_observations)
        )
        self.fast_observations = not self.full_distance_observations


def _coerce_env_config(
    env_cfg: Optional[EnvConfig | Mapping[str, Any]] = None,
    *,
    seed: Optional[int] = None,
) -> EnvConfig:
    if env_cfg is None:
        cfg = EnvConfig()
    elif isinstance(env_cfg, EnvConfig):
        cfg = replace(env_cfg)
    elif isinstance(env_cfg, Mapping):
        cfg = EnvConfig.from_dict(env_cfg)
    else:
        raise TypeError("env_cfg must be None, EnvConfig, or a mapping.")
    if seed is not None:
        cfg.seed = int(seed)
        cfg.__post_init__()
    return cfg


@dataclass
class Survivor:
    id: int
    building_id: int
    position: Position
    discovered: bool
    energy: float
    decay_rate: float
    drone_detectable: bool
    injury_level: str
    helper_id: Optional[int] = None
    state: SurvivorState = SurvivorState.RESCUABLE
    discovered_time: Optional[float] = None
    rescued_time: Optional[float] = None

    def update(self, delta_time: float):
        if self.state != SurvivorState.RESCUABLE or self.helper_id is not None:
            return
        self.energy = max(0.0, self.energy - self.decay_rate * delta_time)
        if self.energy <= 0.0:
            self.state = SurvivorState.DEAD


@dataclass
class Building:
    id: int
    x: float
    y: float
    area_m2: float
    damage: float
    severity: float
    population_capacity: float
    building_type: str
    levels: float
    nearest_road_node: Optional[RoadNode]
    osm_id: str
    use_type: str = "unknown"
    structure_type: str = "unknown"
    occupancy: int = 0
    vulnerability: float = 1.0
    damage_state: int = 0  # 0 none, 1 slight, 2 moderate, 3 severe, 4 collapse
    collapse_prob: float = 0.0
    accessibility: float = 1.0
    estimated_trapped_count: float = 0.0
    confirmed_trapped_count: int = 0
    drone_scanned: bool = False
    bot_searched: bool = False
    medical_triaged: bool = False
    occupants: List[int] = field(default_factory=list)

    @property
    def position(self) -> Position:
        return (self.x, self.y)

    @property
    def footprint_area(self) -> float:
        return self.area_m2

    @property
    def floors(self) -> float:
        return self.levels


@dataclass(frozen=True)
class OSMRoadEdge:
    u: RoadNode
    v: RoadNode
    length_m: float
    highway: str
    lanes: float = 1.0
    speed_kph: float = 20.0


@dataclass(frozen=True)
class OSMBuildingFootprint:
    osm_id: str
    x: float
    y: float
    area_m2: float
    building_type: str
    levels: float
    nearest_road_node: Optional[RoadNode]
    footprint_xy: Tuple[Tuple[Position, ...], ...]
    structure_type: str = "unknown"
    occupancy_hint: Optional[int] = None
    vulnerability_hint: Optional[float] = None


@dataclass(frozen=True)
class OSMStaticScene:
    node_positions: Dict[RoadNode, Position]
    road_edges: List[OSMRoadEdge]
    building_footprints: List[OSMBuildingFootprint]
    center: Position
    extent_m: float
    scenario_name: str = DEFAULT_SCENARIO_MODE
    base: Optional[Position] = None
    hospitals: Tuple[Dict[str, Any], ...] = ()


@dataclass(frozen=True)
class QuakeRescueEnvSpec:
    """Algorithm-facing shape and convention summary for the environment."""

    env_id: str
    max_units: int
    building_count: int
    action_dim_per_unit: int
    action_nvec: Tuple[int, ...]
    action_mask_shape: Tuple[int, int]
    flat_action_mask_shape: Tuple[int, ...]
    observation_keys: Tuple[str, ...]
    unit_types: Tuple[str, ...]
    road_observation_count: int
    no_op_action: int = 0
    assignment_offset: int = 1


class ScenarioLoader:
    """Loads the single supported HIT first-campus cached scenario."""

    @staticmethod
    def load(env: "QuakeRescueEnv") -> OSMStaticScene:
        return env._load_osm_json_scene()


@dataclass
class Unit:
    id: int
    type: str
    position: Position
    state: UnitState = UnitState.IDLE
    route: List[Position] = field(default_factory=list)
    current_segment_start: Position = (0.0, 0.0)
    target_building_id: Optional[int] = None
    target_survivor_id: Optional[int] = None
    target_road_key: Optional[Tuple[RoadNode, RoadNode]] = None
    battery_level: float = 100.0
    fatigue_level: float = 0.0
    work_timer: float = 0.0
    needs_assignment: bool = True
    travel_distance_m: float = 0.0

    @property
    def battery_valid(self) -> int:
        return 1 if self.type in ("drone", "search") else 0

    @property
    def fatigue_valid(self) -> int:
        return 1 if self.type in ("rescue", "medical", "clearance") else 0


class QuakeRescueEnv(gym.Env):
    """Gymnasium environment for the HIT first-campus OSM rescue scene.

    Action space:
        MultiDiscrete([building_count + 1] * max_units). Per unit, 0 = no
        assignment, n = assign building n-1. Building count, road nodes, and
        road segments are read from the cached HIT first-campus scenario JSON.
        Clearance units use the selected building as a local anchor and clear
        the most relevant nearby damaged road segment.

    Observation keys:
        buildings, units, node_to_node_dists, time, rescued, dead, resources.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[EnvConfig | Mapping[str, Any]] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.cfg = _coerce_env_config(cfg)
        cfg = self.cfg
        self.render_mode = render_mode
        self.rng = random.Random(int(cfg.seed))
        self.max_units = sum(self._canonical_resource_pool().values())
        self.static_scene: Optional[OSMStaticScene] = ScenarioLoader.load(self)
        available_buildings = len(self.static_scene.building_footprints)
        if available_buildings <= 0:
            raise ValueError(
                f"No usable buildings found for scenario={self.cfg.scenario_mode!r}."
            )
        # Cap the active building set to cfg.building_target_count so the action
        # and observation tensors stay small. When the source scene has more
        # footprints than requested, a random subset is drawn each episode (see
        # _instantiate_buildings_for_episode), keeping per-step routing cheap.
        requested_buildings = int(self.cfg.building_target_count)
        self.building_target_count = (
            min(requested_buildings, available_buildings)
            if requested_buildings > 0
            else available_buildings
        )
        self.survivor_count = cfg.survivor_count
        self.spatial_extent_m = self.static_scene.extent_m
        self.base: Position = self.static_scene.base or self.static_scene.center

        self.action_space = spaces.MultiDiscrete(
            np.full(self.max_units, self.building_target_count + 1, dtype=np.int64)
        )

        node_count = self.building_target_count + self.max_units
        if cfg.normalize_observations:
            self.observation_space = spaces.Dict(
                {
                    "buildings": spaces.Box(
                        0.0,
                        1.0,
                        shape=(self.building_target_count, BUILDING_OBS_DIM),
                        dtype=np.float32,
                    ),
                    "roads": spaces.Box(
                        0.0,
                        1.0,
                        shape=(self.cfg.max_road_segments_observed, ROAD_OBS_DIM),
                        dtype=np.float32,
                    ),
                    "units": spaces.Box(-1.0, 1.0, shape=(self.max_units, UNIT_OBS_DIM), dtype=np.float32),
                    "node_to_node_dists": spaces.Box(0.0, 1.0, shape=(node_count, node_count), dtype=np.float32),
                    "time": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                    "rescued": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                    "dead": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                    "resources": spaces.Box(0.0, 1.0, shape=(RESOURCE_OBS_DIM,), dtype=np.float32),
                    "global": spaces.Box(0.0, 1.0, shape=(GLOBAL_OBS_DIM,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "buildings": spaces.Box(
                        0.0,
                        np.inf,
                        shape=(self.building_target_count, BUILDING_OBS_DIM),
                        dtype=np.float32,
                    ),
                    "roads": spaces.Box(
                        0.0,
                        np.inf,
                        shape=(self.cfg.max_road_segments_observed, ROAD_OBS_DIM),
                        dtype=np.float32,
                    ),
                    "units": spaces.Box(-1.0, np.inf, shape=(self.max_units, UNIT_OBS_DIM), dtype=np.float32),
                    "node_to_node_dists": spaces.Box(0.0, np.inf, shape=(node_count, node_count), dtype=np.float32),
                    "time": spaces.Box(0.0, float(cfg.max_time), shape=(1,), dtype=np.float32),
                    "rescued": spaces.Box(0.0, float(cfg.survivor_count), shape=(1,), dtype=np.float32),
                    "dead": spaces.Box(0.0, float(cfg.survivor_count), shape=(1,), dtype=np.float32),
                    "resources": spaces.Box(0.0, float(self.max_units), shape=(RESOURCE_OBS_DIM,), dtype=np.float32),
                    "global": spaces.Box(0.0, np.inf, shape=(GLOBAL_OBS_DIM,), dtype=np.float32),
                }
            )

        self.action_space.seed(int(cfg.seed))
        self.observation_space.seed(int(cfg.seed))

        self.current_time = 0.0
        self.rescued_count = 0
        self.dead_count = 0
        self.units: List[Unit] = []
        self.buildings: List[Building] = []
        self.survivors: List[Survivor] = []
        self.road_segments: List[Dict[str, Any]] = []
        self.road_graph_edges: Dict[RoadNode, List[Tuple[RoadNode, float]]] = {}
        self.road_graph_edges_all: Dict[RoadNode, List[Tuple[RoadNode, float]]] = {}
        self.road_segment_map: Dict[Tuple[RoadNode, RoadNode], Dict[str, Any]] = {}
        self.road_node_positions: Dict[RoadNode, Position] = {}
        self.position_to_node: Dict[Tuple[int, int], RoadNode] = {}
        self._road_node_index: List[RoadNode] = []
        self._road_node_coords: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self._road_kdtree = None
        self._nearest_road_node_cache: Dict[Tuple[float, float], RoadNode] = {}
        self.dist_cache: Dict[RoadNode, Dict[RoadNode, float]] = {}
        self.prev_cache: Dict[RoadNode, Dict[RoadNode, RoadNode]] = {}
        self.dist_cache_all: Dict[RoadNode, Dict[RoadNode, float]] = {}
        self.prev_cache_all: Dict[RoadNode, Dict[RoadNode, RoadNode]] = {}
        self.road_network_version = 0
        self.clearance_selection_cache: Dict[Tuple[int, Optional[RoadNode], int], Optional[Tuple[RoadNode, RoadNode]]] = {}
        self.clearance_route_segment_cache: Dict[Tuple[int, int], set[Tuple[RoadNode, RoadNode]]] = {}
        self.initial_blocked_road_count = 0
        self.reopened_road_count = 0
        self.cleared_road_count = 0
        self.road_service_gain = 0.0
        self.invalid_assignments_this_step = 0
        self.invalid_assignments_total = 0
        self.travel_distance_this_step = 0.0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(int(seed))
            self.action_space.seed(int(seed))
            self.observation_space.seed(int(seed))

        self.current_time = 0.0
        self.rescued_count = 0
        self.dead_count = 0
        self.survivor_count = max(0, int(self.cfg.survivor_count))
        self.units = []
        self.buildings = []
        self.survivors = []
        self.invalid_assignments_this_step = 0
        self.invalid_assignments_total = 0
        self.travel_distance_this_step = 0.0

        if self.static_scene is None:
            self.static_scene = ScenarioLoader.load(self)
        self.spatial_extent_m = self.static_scene.extent_m
        self.base = self.static_scene.base or self.static_scene.center
        self._instantiate_buildings_for_episode()
        self._instantiate_roads_for_episode()
        self._update_building_accessibility()
        self._spawn_units()
        self._generate_survivors()
        self._refresh_counts()

        info = {
            "scenario": self.static_scene.scenario_name,
            "scenario_mode": self.cfg.scenario_mode,
            "scenario_file": self.cfg.scenario_file,
            "max_time": self.cfg.max_time,
            "delta_time": self.cfg.delta_time,
            "episode_real_hours": self.cfg.episode_real_hours,
            "real_hours_per_step": self.cfg.real_hours_per_step,
            "center_lat": self.cfg.osm_center_lat,
            "center_lon": self.cfg.osm_center_lon,
            "bbox_size_m": self.cfg.osm_bbox_size_m,
            "road_nodes": len(self.road_node_positions),
            "road_segments": len(self.road_segments),
            "buildings": len(self.buildings),
            "survivors": self.survivor_count,
            "initial_blocked_road_count": self.initial_blocked_road_count,
        }
        return self._get_observation(), info

    def step(self, actions: Optional[Sequence[int] | np.ndarray]):
        actions = self._normalize_actions(actions)
        self.invalid_assignments_this_step = 0
        self.travel_distance_this_step = 0.0
        prev_rescued = self.rescued_count
        prev_dead = self.dead_count
        prev_scanned = sum(1 for b in self.buildings if b.drone_scanned)
        prev_searched = sum(1 for b in self.buildings if b.bot_searched)
        prev_discovered = sum(1 for s in self.survivors if s.discovered)
        prev_triaged = sum(1 for b in self.buildings if b.medical_triaged)
        prev_reopened = self.reopened_road_count
        prev_cleared = self.cleared_road_count

        self.current_time += self.cfg.delta_time
        for unit in self.units:
            self._update_unit(unit, actions[unit.id])
        for survivor in self.survivors:
            survivor.update(self.cfg.delta_time)

        self._refresh_counts()
        terminated = self.rescued_count + self.dead_count >= self.survivor_count
        truncated = self.current_time >= self.cfg.max_time
        ended = terminated or truncated
        reward = self._base_reward(prev_rescued, prev_dead, ended)
        info: Dict[str, Any] = {
            "step_facts": self._step_facts(
                prev_rescued,
                prev_dead,
                prev_scanned,
                prev_searched,
                prev_discovered,
                prev_triaged,
                prev_reopened,
                prev_cleared,
                ended,
            )
        }
        if ended:
            info.update(self._episode_metrics())
        return self._get_observation(), float(reward), bool(terminated), bool(truncated), info

    def action_masks(self) -> np.ndarray:
        return self.get_action_mask(flat=True)

    def get_action_mask(self, flat: bool = True) -> np.ndarray:
        """Return legal assignment masks for the current state.

        The flat format is compatible with maskable MultiDiscrete algorithms:
        it concatenates one ``building_count + 1`` mask per unit. Use
        ``flat=False`` for a ``(max_units, building_count + 1)`` view.
        """

        n = self.building_target_count + 1
        masks = np.zeros(self.max_units * n, dtype=bool)
        buildings = self.buildings
        if not buildings:
            for unit in self.units:
                masks[unit.id * n] = True
            return masks if flat else masks.reshape(self.max_units, n)

        # Precompute per-building data once per call. The expensive routing work
        # (nearest-node + Dijkstra) is hoisted out of the per-building loop and
        # the remaining checks are vectorized with numpy.
        b_ids = np.fromiter((b.id for b in buildings), dtype=np.int64, count=len(buildings))
        b_road_nodes = np.fromiter(
            (
                self._building_road_node_id(b)
                for b in buildings
            ),
            dtype=np.int64,
            count=len(buildings),
        )
        drone_ok = np.fromiter(
            (not b.drone_scanned for b in buildings), dtype=bool, count=len(buildings)
        )
        search_ok = np.fromiter(
            (not b.bot_searched for b in buildings), dtype=bool, count=len(buildings)
        )
        rescue_ok = np.fromiter(
            (self._available_survivor_in_building(b, -1) for b in buildings),
            dtype=bool,
            count=len(buildings),
        )
        medical_ok = np.fromiter(
            (
                (not b.medical_triaged) and self._discovered_rescuable_count(b) > 0
                for b in buildings
            ),
            dtype=bool,
            count=len(buildings),
        )
        base_ok_by_type = {
            "search": search_ok,
            "rescue": rescue_ok,
            "medical": medical_ok,
        }

        for unit in self.units:
            offset = unit.id * n
            masks[offset] = True
            if not unit.needs_assignment:
                continue

            if unit.type == "drone":
                # Drones fly directly; no ground reachability constraint.
                valid_ids = b_ids[drone_ok]
            elif unit.type == "clearance":
                # Clearance target selection is path/segment dependent and kept
                # as an explicit loop (only a couple of clearance units exist).
                valid_ids = np.fromiter(
                    (
                        b.id
                        for b in buildings
                        if self._select_clearance_segment(b, start=unit.position) is not None
                    ),
                    dtype=np.int64,
                )
            else:
                base_ok = base_ok_by_type.get(unit.type)
                if base_ok is None:
                    continue
                src_node = self._nearest_road_node(unit.position)
                if src_node is None:
                    continue
                dist, _ = self._dijkstra(src_node)
                reachable_nodes = np.fromiter(dist.keys(), dtype=np.int64, count=len(dist))
                reachable = np.isin(b_road_nodes, reachable_nodes)
                valid_ids = b_ids[base_ok & reachable]

            if len(valid_ids):
                masks[offset + valid_ids + 1] = True
        return masks if flat else masks.reshape(self.max_units, n)

    @property
    def action_dim_per_unit(self) -> int:
        return self.building_target_count + 1

    def noop_action(self) -> np.ndarray:
        return np.zeros(self.max_units, dtype=np.int64)

    def valid_actions_for_unit(self, unit_id: int) -> np.ndarray:
        if unit_id < 0 or unit_id >= self.max_units:
            raise IndexError(f"unit_id={unit_id} is outside [0, {self.max_units}).")
        return np.flatnonzero(self.get_action_mask(flat=False)[unit_id]).astype(np.int64)

    def sample_valid_action(self, rng: Optional[Any] = None) -> np.ndarray:
        """Sample one valid MultiDiscrete action without touching env dynamics."""

        mask = self.get_action_mask(flat=False)
        generator = rng if rng is not None else self.np_random
        actions = np.zeros(self.max_units, dtype=np.int64)
        for unit_id in range(self.max_units):
            valid = np.flatnonzero(mask[unit_id])
            if len(valid) == 0:
                continue
            actions[unit_id] = int(generator.choice(valid))
        return actions

    def decode_action(self, actions: Optional[Sequence[int] | np.ndarray]) -> List[Dict[str, Any]]:
        normalized = self._normalize_actions(actions)
        decoded: List[Dict[str, Any]] = []
        for unit_id, action in enumerate(normalized):
            unit_type = self.units[unit_id].type if unit_id < len(self.units) else None
            building_id = int(action) - 1 if int(action) > 0 else None
            decoded.append(
                {
                    "unit_id": unit_id,
                    "unit_type": unit_type,
                    "action": int(action),
                    "building_id": building_id,
                    "is_noop": int(action) == 0,
                }
            )
        return decoded

    def get_env_spec(self) -> QuakeRescueEnvSpec:
        observation_keys = tuple(self.observation_space.spaces.keys())
        action_nvec = tuple(int(v) for v in self.action_space.nvec)
        return QuakeRescueEnvSpec(
            env_id=ENV_ID,
            max_units=int(self.max_units),
            building_count=int(self.building_target_count),
            action_dim_per_unit=int(self.action_dim_per_unit),
            action_nvec=action_nvec,
            action_mask_shape=(int(self.max_units), int(self.action_dim_per_unit)),
            flat_action_mask_shape=(int(self.max_units * self.action_dim_per_unit),),
            observation_keys=observation_keys,
            unit_types=UNIT_TYPE_ORDER,
            road_observation_count=int(self.cfg.max_road_segments_observed),
        )

    def get_env_spec_dict(self) -> Dict[str, Any]:
        return asdict(self.get_env_spec())

    def get_metrics(self) -> Dict[str, Any]:
        return self._episode_metrics()

    # ------------------------------------------------------------------
    # OSM loading and conversion
    # ------------------------------------------------------------------

    def _load_synthetic_scene(self) -> OSMStaticScene:
        key = (
            "synthetic",
            int(self.cfg.seed),
            int(self.cfg.synthetic_grid_size),
            int(self.cfg.building_target_count),
            round(float(self.cfg.osm_bbox_size_m), 1),
        )
        cached = _STATIC_OSM_CACHE.get(key)
        if cached is not None:
            return cached

        rng = random.Random(int(self.cfg.seed))
        extent = float(self.cfg.osm_bbox_size_m)
        grid_size = max(4, int(self.cfg.synthetic_grid_size))
        spacing = extent / float(grid_size - 1)
        node_positions: Dict[RoadNode, Position] = {}
        for gy in range(grid_size):
            for gx in range(grid_size):
                node = gy * grid_size + gx
                jitter = spacing * 0.07
                x = gx * spacing + (rng.random() - 0.5) * jitter
                y = gy * spacing + (rng.random() - 0.5) * jitter
                if gx in (0, grid_size - 1):
                    x = gx * spacing
                if gy in (0, grid_size - 1):
                    y = gy * spacing
                node_positions[node] = (float(min(max(x, 0.0), extent)), float(min(max(y, 0.0), extent)))

        road_edges: List[OSMRoadEdge] = []
        for gy in range(grid_size):
            for gx in range(grid_size):
                u = gy * grid_size + gx
                if gx + 1 < grid_size:
                    v = gy * grid_size + gx + 1
                    road_edges.append(self._synthetic_edge(u, v, node_positions, gx, gy, grid_size))
                if gy + 1 < grid_size:
                    v = (gy + 1) * grid_size + gx
                    road_edges.append(self._synthetic_edge(u, v, node_positions, gx, gy, grid_size))

        building_types = [
            "residential",
            "apartments",
            "dormitory",
            "school",
            "university",
            "hospital",
            "commercial",
            "office",
            "retail",
        ]
        footprints: List[OSMBuildingFootprint] = []
        for bid in range(self.building_target_count):
            anchor = rng.choice(list(node_positions.values()))
            offset_radius = spacing * rng.uniform(0.18, 0.42)
            theta = rng.random() * math.tau
            x = min(max(anchor[0] + math.cos(theta) * offset_radius, 20.0), extent - 20.0)
            y = min(max(anchor[1] + math.sin(theta) * offset_radius, 20.0), extent - 20.0)
            btype = rng.choices(
                building_types,
                weights=[22, 18, 8, 6, 7, 3, 10, 10, 8],
                k=1,
            )[0]
            area = self._synthetic_area_for_type(btype, rng)
            levels = self._synthetic_levels_for_type(btype, rng)
            structure = self._structure_for_type(btype, rng)
            nearest = self._nearest_node((x, y), node_positions)
            footprints.append(
                OSMBuildingFootprint(
                    osm_id=f"synthetic-{bid}",
                    x=float(x),
                    y=float(y),
                    area_m2=float(area),
                    building_type=btype,
                    levels=float(levels),
                    nearest_road_node=nearest,
                    footprint_xy=self._square_footprint((x, y), area),
                    structure_type=structure,
                )
            )

        center = (extent / 2.0, extent / 2.0)
        base_node = self._nearest_node(center, node_positions)
        scene = OSMStaticScene(
            node_positions=node_positions,
            road_edges=road_edges,
            building_footprints=footprints,
            center=center,
            extent_m=extent,
            scenario_name="synthetic",
            base=node_positions.get(base_node, center) if base_node is not None else center,
        )
        _STATIC_OSM_CACHE[key] = scene
        return scene

    def _load_osm_json_scene(self) -> OSMStaticScene:
        if not self.cfg.scenario_file:
            raise ValueError(
                "scenario_file is required for the fixed HIT first-campus scenario."
            )
        path = Path(self.cfg.scenario_file).expanduser()
        if path.name != DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME:
            raise ValueError(
                "scenario_file is fixed to "
                f"{DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME!r}; "
                "other scenario JSON files are not supported."
            )
        if not path.exists():
            raise FileNotFoundError(
                f"Cached HIT first-campus scenario_file={path} does not exist. "
                "Only the configured cached HIT first-campus JSON scenario is supported."
            )
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        scale = float(self.cfg.coordinate_scale_m)
        raw_node_positions = data.get("road_nodes", data.get("nodes", []))
        raw_to_node: Dict[Any, RoadNode] = {}
        node_positions: Dict[RoadNode, Position] = {}
        for raw in raw_node_positions:
            raw_id = raw.get("id", len(raw_to_node))
            node = len(raw_to_node)
            raw_to_node[raw_id] = node
            node_positions[node] = (
                self._safe_float(raw.get("x", raw.get("lon", 0.0))) * scale,
                self._safe_float(raw.get("y", raw.get("z", raw.get("lat", 0.0)))) * scale,
            )

        road_edges: List[OSMRoadEdge] = []
        roads = data.get("roads", data.get("road_edges", []))
        for ridx, road in enumerate(roads):
            u_raw = road.get("u", road.get("from", road.get("source", ridx * 2)))
            v_raw = road.get("v", road.get("to", road.get("target", ridx * 2 + 1)))
            if u_raw not in raw_to_node:
                u_pos = self._road_endpoint_from_json(road, "u", scale)
                if u_pos is not None:
                    raw_to_node[u_raw] = len(raw_to_node)
                    node_positions[raw_to_node[u_raw]] = u_pos
            if v_raw not in raw_to_node:
                v_pos = self._road_endpoint_from_json(road, "v", scale)
                if v_pos is not None:
                    raw_to_node[v_raw] = len(raw_to_node)
                    node_positions[raw_to_node[v_raw]] = v_pos

        if not node_positions:
            node_positions, raw_to_node = self._fallback_json_node_layout(data, roads, scale)

        for ridx, road in enumerate(roads):
            u_raw = road.get("u", road.get("from", road.get("source", ridx * 2)))
            v_raw = road.get("v", road.get("to", road.get("target", ridx * 2 + 1)))
            if u_raw not in raw_to_node or v_raw not in raw_to_node:
                continue
            u = raw_to_node[u_raw]
            v = raw_to_node[v_raw]
            if u == v:
                continue
            u_pos = node_positions[u]
            v_pos = node_positions[v]
            length = self._safe_float(road.get("length_m", road.get("length", 0.0))) * scale
            if length <= 0.0:
                length = max(math.hypot(u_pos[0] - v_pos[0], u_pos[1] - v_pos[1]), 1.0)
            road_edges.append(
                OSMRoadEdge(
                    u=u,
                    v=v,
                    length_m=float(length),
                    highway=self._clean_osm_value(road.get("road_type", road.get("highway", "road"))),
                    lanes=max(1.0, self._safe_float(road.get("lanes", 1.0), 1.0)),
                    speed_kph=max(5.0, self._safe_float(road.get("speed_kph", road.get("speed", 25.0)), 25.0)),
                )
            )

        if not road_edges:
            road_edges = self._connect_json_nodes(node_positions)

        footprints: List[OSMBuildingFootprint] = []
        for idx, raw in enumerate(data.get("buildings", [])):
            x = self._safe_float(raw.get("x", raw.get("lon", 0.0))) * scale
            y = self._safe_float(raw.get("y", raw.get("z", raw.get("lat", 0.0)))) * scale
            area = self._safe_float(raw.get("footprint_area", raw.get("area_m2", raw.get("area", 120.0))), 120.0)
            area *= scale * scale
            btype = self._clean_osm_value(raw.get("use_type", raw.get("building_type", raw.get("building", "yes"))))
            levels = self._building_levels_from_source(
                raw.get("floors", raw.get("levels")),
                btype,
                raw.get("id", idx),
            )
            nearest_raw = raw.get("nearest_road_node")
            nearest = raw_to_node.get(nearest_raw) if nearest_raw is not None else self._nearest_node((x, y), node_positions)
            footprint_xy = self._json_footprint(raw, (x, y), area, scale)
            vulnerability_hint = raw.get("vulnerability")
            if vulnerability_hint is None:
                vulnerability_hint = self._vulnerability_from_class(raw.get("vulnerability_class"))
            occupancy_hint = raw.get("occupancy", raw.get("occupancy_day", raw.get("occupancy_night")))
            footprints.append(
                OSMBuildingFootprint(
                    osm_id=str(raw.get("id", idx)),
                    x=float(x),
                    y=float(y),
                    area_m2=float(max(area, 1.0)),
                    building_type=btype,
                    levels=float(max(levels, 1.0)),
                    nearest_road_node=nearest,
                    footprint_xy=footprint_xy,
                    structure_type=self._clean_osm_value(raw.get("structure_type", "unknown")),
                    occupancy_hint=int(occupancy_hint) if occupancy_hint is not None else None,
                    vulnerability_hint=float(vulnerability_hint) if vulnerability_hint is not None else None,
                )
            )

        if not footprints:
            raise ValueError(f"No usable buildings found in scenario_file={path}.")

        xs = [pos[0] for pos in node_positions.values()] + [b.x for b in footprints]
        ys = [pos[1] for pos in node_positions.values()] + [b.y for b in footprints]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        declared_extent = self._safe_float(data.get("bbox_size_m"), 0.0) * scale
        local_units = self._clean_osm_value(data.get("coordinate_units")) in (
            "local_meters",
            "local_meter",
            "meters",
            "meter",
        )
        if local_units and declared_extent > 0.0:
            extent = declared_extent
            shift_x = 0.0
            shift_y = 0.0
        else:
            extent = max(max_x - min_x, max_y - min_y, 1.0)
            shift_x = -min_x
            shift_y = -min_y
        if abs(shift_x) > 1e-9 or abs(shift_y) > 1e-9:
            node_positions = {n: (p[0] + shift_x, p[1] + shift_y) for n, p in node_positions.items()}
            shifted: List[OSMBuildingFootprint] = []
            for b in footprints:
                shifted.append(
                    OSMBuildingFootprint(
                        osm_id=b.osm_id,
                        x=b.x + shift_x,
                        y=b.y + shift_y,
                        area_m2=b.area_m2,
                        building_type=b.building_type,
                        levels=b.levels,
                        nearest_road_node=b.nearest_road_node,
                        footprint_xy=tuple(
                            tuple((x + shift_x, y + shift_y) for x, y in ring)
                            for ring in b.footprint_xy
                        ),
                        structure_type=b.structure_type,
                        occupancy_hint=b.occupancy_hint,
                        vulnerability_hint=b.vulnerability_hint,
                    )
                )
            footprints = shifted

        base = self._json_base(data, scale)
        if base is not None:
            base = (base[0] + shift_x, base[1] + shift_y)
        center = base or ((extent * 0.5, extent * 0.5) if local_units else ((max_x - min_x) * 0.5, (max_y - min_y) * 0.5))
        return OSMStaticScene(
            node_positions=node_positions,
            road_edges=road_edges,
            building_footprints=footprints,
            center=center,
            extent_m=float(max(extent, self.cfg.osm_bbox_size_m if extent <= 1.0 else extent)),
            scenario_name=str(data.get("area_name", path.stem)),
            base=base,
            hospitals=tuple(data.get("hospitals", [])),
        )

    def _is_default_hit_first_campus_scenario_path(self, path: Path) -> bool:
        resolved = path.resolve(strict=False)
        current_default = (
            Path(self.cfg.osm_cache_dir or DEFAULT_OSM_CACHE_DIR).expanduser()
            / DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME
        )
        return resolved in {
            DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILE.resolve(strict=False),
            current_default.resolve(strict=False),
        }

    def _write_osm_json_scene(self, path: Path, scene: OSMStaticScene):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "area_name": DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_NAME,
            "source": "real_osm",
            "description": "2 km x 2 km OSM quake-rescue scenario around HIT first campus",
            "center_lat": self.cfg.osm_center_lat,
            "center_lon": self.cfg.osm_center_lon,
            "bbox_size_m": self.cfg.osm_bbox_size_m,
            "coordinate_units": "local_meters",
            "base": self._jsonable_position(scene.base or scene.center),
            "road_nodes": [
                {"id": int(node), "x": float(pos[0]), "y": float(pos[1])}
                for node, pos in sorted(scene.node_positions.items())
            ],
            "roads": [
                {
                    "from": int(edge.u),
                    "to": int(edge.v),
                    "length_m": float(edge.length_m),
                    "highway": edge.highway,
                    "lanes": float(edge.lanes),
                    "speed_kph": float(edge.speed_kph),
                }
                for edge in scene.road_edges
            ],
            "buildings": [
                {
                    "id": footprint.osm_id,
                    "x": float(footprint.x),
                    "y": float(footprint.y),
                    "area_m2": float(footprint.area_m2),
                    "building_type": footprint.building_type,
                    "levels": float(footprint.levels),
                    "nearest_road_node": footprint.nearest_road_node,
                    "footprint": [
                        [[float(x), float(y)] for x, y in ring]
                        for ring in footprint.footprint_xy
                    ],
                    "structure_type": footprint.structure_type,
                    "occupancy": footprint.occupancy_hint,
                    "vulnerability": footprint.vulnerability_hint,
                }
                for footprint in scene.building_footprints
            ],
            "hospitals": list(scene.hospitals),
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _jsonable_position(self, pos: Position) -> Dict[str, float]:
        return {"x": float(pos[0]), "y": float(pos[1])}

    def _load_static_osm_scene(self) -> OSMStaticScene:
        key = (
            round(float(self.cfg.osm_center_lat), 7),
            round(float(self.cfg.osm_center_lon), 7),
            round(float(self.cfg.osm_bbox_size_m), 1),
            self.cfg.osm_network_type,
            float(self.cfg.min_building_area_m2),
        )
        cached = _STATIC_OSM_CACHE.get(key)
        if cached is not None:
            return cached

        try:
            import geopandas as gpd
            import osmnx as ox
            from shapely.geometry import Point
        except ImportError as exc:
            raise ImportError(
                "This real-map environment needs osmnx, geopandas, and shapely. "
                "Install them with: pip install -r requirements.txt"
            ) from exc

        if self.cfg.osm_cache_dir:
            cache_dir = Path(self.cfg.osm_cache_dir).expanduser()
            cache_dir.mkdir(parents=True, exist_ok=True)
            ox.settings.cache_folder = str(cache_dir)
        ox.settings.use_cache = True

        bbox = self._bbox_from_center(
            self.cfg.osm_center_lat,
            self.cfg.osm_center_lon,
            self.cfg.osm_bbox_size_m,
        )
        graph = self._graph_from_bbox(ox, bbox)
        graph = ox.project_graph(graph)
        crs = graph.graph.get("crs")

        center_point = gpd.GeoSeries(
            [Point(self.cfg.osm_center_lon, self.cfg.osm_center_lat)],
            crs="EPSG:4326",
        ).to_crs(crs).iloc[0]
        half = float(self.cfg.osm_bbox_size_m) / 2.0
        origin_x = float(center_point.x) - half
        origin_y = float(center_point.y) - half
        extent = float(self.cfg.osm_bbox_size_m)

        raw_to_local_node: Dict[Any, RoadNode] = {}
        node_positions: Dict[RoadNode, Position] = {}
        for raw_id, data in graph.nodes(data=True):
            x = float(data["x"]) - origin_x
            y = float(data["y"]) - origin_y
            if -100.0 <= x <= extent + 100.0 and -100.0 <= y <= extent + 100.0:
                node = len(raw_to_local_node)
                raw_to_local_node[raw_id] = node
                node_positions[node] = (x, y)

        edge_by_pair: Dict[Tuple[RoadNode, RoadNode], OSMRoadEdge] = {}
        for raw_u, raw_v, data in graph.edges(data=True):
            if raw_u not in raw_to_local_node or raw_v not in raw_to_local_node:
                continue
            u = raw_to_local_node[raw_u]
            v = raw_to_local_node[raw_v]
            if u == v:
                continue
            key2 = self._segment_key(u, v)
            length = self._edge_length_m(data, node_positions[u], node_positions[v])
            highway = self._clean_osm_value(data.get("highway", "road"))
            prev = edge_by_pair.get(key2)
            if prev is None or length < prev.length_m:
                edge_by_pair[key2] = OSMRoadEdge(
                    u=u,
                    v=v,
                    length_m=length,
                    highway=highway,
                    lanes=max(1.0, self._safe_float(data.get("lanes", 1.0), 1.0)),
                    speed_kph=max(5.0, self._safe_float(data.get("maxspeed", 25.0), 25.0)),
                )

        buildings_gdf = self._features_from_bbox(ox, bbox)
        if buildings_gdf.empty:
            raise ValueError("OSM returned no buildings in the configured 2 km x 2 km bbox.")
        buildings_gdf = buildings_gdf.to_crs(crs)
        footprints = self._extract_building_footprints(
            buildings_gdf,
            node_positions,
            origin_x,
            origin_y,
            extent,
        )
        if not footprints:
            raise ValueError("No usable OSM buildings were found in the configured 2 km x 2 km bbox.")

        sorted_footprints = sorted(footprints, key=lambda b: (-b.area_m2, b.x, b.y, b.osm_id))
        scene = OSMStaticScene(
            node_positions=node_positions,
            road_edges=list(edge_by_pair.values()),
            building_footprints=sorted_footprints,
            center=(half, half),
            extent_m=extent,
            scenario_name="real_osm",
            base=(half, half),
        )
        _STATIC_OSM_CACHE[key] = scene
        return scene

    def _bbox_from_center(self, lat: float, lon: float, size_m: float) -> Tuple[float, float, float, float]:
        half = size_m / 2.0
        meters_per_lat = 111_320.0
        meters_per_lon = meters_per_lat * max(math.cos(math.radians(lat)), 1e-6)
        dlat = half / meters_per_lat
        dlon = half / meters_per_lon
        west = lon - dlon
        south = lat - dlat
        east = lon + dlon
        north = lat + dlat
        return west, south, east, north

    def _graph_from_bbox(self, ox, bbox: Tuple[float, float, float, float]):
        try:
            return ox.graph_from_bbox(
                bbox,
                network_type=self.cfg.osm_network_type,
                simplify=True,
                retain_all=False,
                truncate_by_edge=True,
            )
        except TypeError:
            west, south, east, north = bbox
            return ox.graph_from_bbox(
                north,
                south,
                east,
                west,
                network_type=self.cfg.osm_network_type,
                simplify=True,
                retain_all=False,
                truncate_by_edge=True,
            )

    def _features_from_bbox(self, ox, bbox: Tuple[float, float, float, float]):
        try:
            return ox.features_from_bbox(bbox, self.cfg.osm_building_tags)
        except TypeError:
            west, south, east, north = bbox
            if hasattr(ox, "geometries_from_bbox"):
                return ox.geometries_from_bbox(north, south, east, west, tags=self.cfg.osm_building_tags)
            return ox.features_from_bbox(north, south, east, west, tags=self.cfg.osm_building_tags)

    def _extract_building_footprints(
        self,
        buildings_gdf,
        node_positions: Dict[RoadNode, Position],
        origin_x: float,
        origin_y: float,
        extent: float,
    ) -> List[OSMBuildingFootprint]:
        footprints: List[OSMBuildingFootprint] = []
        for idx, row in buildings_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            area = float(geom.area)
            if area < self.cfg.min_building_area_m2:
                continue
            centroid = geom.centroid
            x = float(centroid.x) - origin_x
            y = float(centroid.y) - origin_y
            if not (0.0 <= x <= extent and 0.0 <= y <= extent):
                continue
            btype = self._clean_osm_value(row.get("building", "yes"))
            levels = self._building_levels_from_source(
                row.get("building:levels", row.get("levels")),
                btype,
                idx,
            )
            nearest = self._nearest_node((x, y), node_positions)
            footprints.append(
                OSMBuildingFootprint(
                    osm_id=str(idx),
                    x=x,
                    y=y,
                    area_m2=area,
                    building_type=btype,
                    levels=levels,
                    nearest_road_node=nearest,
                    footprint_xy=self._local_geometry_exteriors(geom, origin_x, origin_y),
                )
            )
        return footprints

    def _local_geometry_exteriors(
        self,
        geom,
        origin_x: float,
        origin_y: float,
    ) -> Tuple[Tuple[Position, ...], ...]:
        polygons = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        rings: List[Tuple[Position, ...]] = []
        for polygon in polygons:
            coords = tuple(
                (float(x) - origin_x, float(y) - origin_y)
                for x, y in polygon.exterior.coords
            )
            if len(coords) >= 4:
                rings.append(coords)
        return tuple(rings)

    # ------------------------------------------------------------------
    # Episode generation
    # ------------------------------------------------------------------

    def _instantiate_buildings_for_episode(self):
        assert self.static_scene is not None
        epicenter = self._sample_epicenter()
        self.buildings = []
        footprints = self.static_scene.building_footprints
        if len(footprints) > self.building_target_count:
            indices = sorted(
                self.rng.sample(range(len(footprints)), self.building_target_count)
            )
            footprints = [footprints[i] for i in indices]
        for footprint in footprints:
            damage, vulnerability, damage_state, collapse_prob = self._sample_building_damage_profile(
                footprint,
                epicenter,
            )
            population = self._estimate_population(footprint)
            occupancy = int(max(1, round(population)))
            estimated_trapped = self._estimate_initial_trapped(occupancy, damage_state, damage)
            self.buildings.append(
                Building(
                    id=len(self.buildings),
                    x=footprint.x,
                    y=footprint.y,
                    area_m2=footprint.area_m2,
                    damage=damage,
                    severity=damage,
                    population_capacity=population,
                    building_type=footprint.building_type,
                    levels=footprint.levels,
                    nearest_road_node=footprint.nearest_road_node,
                    osm_id=footprint.osm_id,
                    use_type=footprint.building_type,
                    structure_type=footprint.structure_type,
                    occupancy=occupancy,
                    vulnerability=vulnerability,
                    damage_state=damage_state,
                    collapse_prob=collapse_prob,
                    estimated_trapped_count=estimated_trapped,
                )
            )

    def _instantiate_roads_for_episode(self):
        assert self.static_scene is not None
        self.road_node_positions = dict(self.static_scene.node_positions)
        self.position_to_node = {
            self._position_key(pos): node for node, pos in self.road_node_positions.items()
        }
        self._build_road_kdtree()
        self.road_segments = []
        self.road_segment_map = {}
        self.road_graph_edges = {node: [] for node in self.road_node_positions}
        self.road_graph_edges_all = {node: [] for node in self.road_node_positions}
        self.dist_cache = {}
        self.prev_cache = {}
        self.dist_cache_all = {}
        self.prev_cache_all = {}
        self.road_network_version = 0
        self.clearance_selection_cache = {}
        self.clearance_route_segment_cache = {}
        self.initial_blocked_road_count = 0
        self.reopened_road_count = 0
        self.cleared_road_count = 0
        self.road_service_gain = 0.0

        for edge in self.static_scene.road_edges:
            u_pos = self.road_node_positions[edge.u]
            v_pos = self.road_node_positions[edge.v]
            damage = self._sample_road_damage(edge, u_pos, v_pos)
            blocked = damage >= self.cfg.road_critical_threshold or self.rng.random() < self.cfg.road_closed_chance
            segment = {
                "from": edge.u,
                "to": edge.v,
                "length_m": edge.length_m,
                "highway": edge.highway,
                "road_type": edge.highway,
                "lanes": edge.lanes,
                "speed_kph": edge.speed_kph,
                "damage": damage,
                "blocked": blocked,
                "initially_blocked": blocked,
                "clearance_time": self._clearance_time(edge, damage, blocked),
                "clearance_progress": 0.0,
                "cleared": False,
                "capacity": self._road_capacity(edge, damage, blocked),
                "criticality": self._road_criticality(edge),
                "cost": 0.0,
                "weight": 1.0,
            }
            self._update_road_segment_cost(segment)
            self.road_segments.append(segment)
            self.road_segment_map[self._segment_key(edge.u, edge.v)] = segment
            self.road_graph_edges_all[edge.u].append((edge.v, float(segment["cost"])))
            self.road_graph_edges_all[edge.v].append((edge.u, float(segment["cost"])))
            if not blocked:
                self.road_graph_edges[edge.u].append((edge.v, float(segment["cost"])))
                self.road_graph_edges[edge.v].append((edge.u, float(segment["cost"])))
            else:
                self.initial_blocked_road_count += 1

        base_anchor = self.static_scene.base or self.static_scene.center
        center_node = self._nearest_road_node(base_anchor)
        if center_node is not None:
            self.base = self.road_node_positions[center_node]
            self._ensure_node_not_isolated(center_node)

    def _spawn_units(self):
        unit_id = 0
        resource_pool = self._canonical_resource_pool()
        for unit_type in UNIT_TYPE_ORDER:
            for _ in range(resource_pool.get(unit_type, 0)):
                battery = 100.0 if unit_type in ("drone", "search") else 0.0
                self.units.append(
                    Unit(
                        id=unit_id,
                        type=unit_type,
                        position=self.base,
                        current_segment_start=self.base,
                        battery_level=battery,
                    )
                )
                unit_id += 1

    def _generate_survivors(self):
        counts = self._sample_survivor_counts_by_building()
        sid = 0
        for building, count in zip(self.buildings, counts):
            for _ in range(count):
                injury_level, energy, decay = self._sample_injury(building)
                radius = min(max(math.sqrt(max(building.area_m2, 1.0) / math.pi), 3.0), 35.0)
                theta = self.rng.random() * math.tau
                r = radius * math.sqrt(self.rng.random())
                pos = (
                    min(max(building.x + math.cos(theta) * r, 0.0), self.spatial_extent_m),
                    min(max(building.y + math.sin(theta) * r, 0.0), self.spatial_extent_m),
                )
                discovered_prob = max(
                    0.03,
                    self.cfg.initial_discovered_ratio
                    * (1.0 - building.damage * 0.30)
                    * (0.8 + 0.2 * building.accessibility),
                )
                discovered = self.rng.random() < discovered_prob
                survivor = Survivor(
                    id=sid,
                    building_id=building.id,
                    position=pos,
                    discovered=discovered,
                    energy=energy,
                    decay_rate=decay,
                    drone_detectable=self.rng.random() < self._drone_detectability(building),
                    injury_level=injury_level,
                    discovered_time=0.0 if discovered else None,
                )
                self.survivors.append(survivor)
                building.occupants.append(sid)
                sid += 1
        self.survivor_count = len(self.survivors)

    def _sample_epicenter(self) -> Position:
        center = self.spatial_extent_m / 2.0
        jitter = self.spatial_extent_m * max(float(self.cfg.epicenter_jitter_ratio), 0.0)
        return (
            min(max(center + (self.rng.random() - 0.5) * jitter, 0.0), self.spatial_extent_m),
            min(max(center + (self.rng.random() - 0.5) * jitter, 0.0), self.spatial_extent_m),
        )

    def _sample_building_damage_profile(
        self,
        building: OSMBuildingFootprint,
        epicenter: Position,
    ) -> Tuple[float, float, int, float]:
        dist = math.hypot(building.x - epicenter[0], building.y - epicenter[1])
        scenario_factor = self._scenario_intensity_factor()
        attenuation = math.exp(-dist / max(self.spatial_extent_m * 0.42, 1.0))
        local_site_factor = 0.88 + self.rng.random() * 0.24
        ground_motion = min(max(self.cfg.base_intensity * scenario_factor * attenuation * local_site_factor, 0.0), 1.35)
        vulnerability = building.vulnerability_hint or self._building_vulnerability(
            building.building_type,
            building.structure_type,
        )
        levels_factor = min(max((building.levels - 1.0) / 8.0, 0.0), 0.35)
        noise = (self.rng.random() - 0.5) * 0.18
        damage = float(min(max(0.08 + 0.72 * ground_motion * vulnerability + levels_factor + noise, 0.0), 1.0))
        damage_state = self._damage_state_from_score(damage)
        collapse_prob = self._collapse_probability(damage, damage_state, vulnerability)
        return damage, float(vulnerability), damage_state, collapse_prob

    def _sample_road_damage(self, edge: OSMRoadEdge, u_pos: Position, v_pos: Position) -> float:
        mid = ((u_pos[0] + v_pos[0]) * 0.5, (u_pos[1] + v_pos[1]) * 0.5)
        # Stronger building->road damage coupling (wider radius, slower spatial
        # decay, higher weight) so collapsed/high-value buildings tend to block
        # their access roads, making clearance an access gate rather than a
        # rarely-used side activity.
        coupled = 0.0
        for building in self.buildings:
            dist = math.hypot(mid[0] - building.x, mid[1] - building.y)
            if dist <= 180.0:
                collapse_factor = 0.65 * building.collapse_prob + 0.16 * building.damage_state
                coupled = max(
                    coupled,
                    (building.damage + collapse_factor) * math.exp(-dist / 90.0),
                )
        road_factor = self._road_vulnerability(edge.highway)
        arterial_resilience = max(0.72, 1.18 - 0.12 * edge.lanes)
        noise = self.rng.random() * 0.10
        return float(min(max(0.03 * road_factor + 0.95 * coupled * arterial_resilience + noise, 0.0), 1.0))

    # ------------------------------------------------------------------
    # Unit dynamics
    # ------------------------------------------------------------------

    def _update_unit(self, unit: Unit, action: int):
        if unit.state == UnitState.IDLE and action > 0:
            building = self.get_building(action - 1)
            if building is None or not self._assign_unit(unit, building):
                self.invalid_assignments_this_step += 1
                self.invalid_assignments_total += 1

        if unit.state == UnitState.MOVING:
            self._move_unit(unit)
        elif unit.state == UnitState.WORKING:
            self._work_unit(unit)
        elif unit.state == UnitState.RESTING:
            unit.fatigue_level = max(0.0, unit.fatigue_level - self.cfg.fatigue_recovery_rate * self.cfg.delta_time)
            if unit.fatigue_level <= 0.0:
                self._set_idle(unit)
        elif unit.state == UnitState.RECHARGING:
            unit.battery_level = min(100.0, unit.battery_level + self.cfg.battery_recharge_rate * self.cfg.delta_time)
            if unit.battery_level >= 100.0:
                self._set_idle(unit)

    def _assign_unit(self, unit: Unit, building: Building) -> bool:
        if unit.type == "drone" and building.drone_scanned:
            return False
        if unit.type == "search" and building.bot_searched:
            return False
        if unit.type == "rescue" and not self._available_survivor_in_building(building, unit.id):
            return False
        if unit.type == "medical" and (
            building.medical_triaged or self._discovered_rescuable_count(building) <= 0
        ):
            return False
        if unit.type == "clearance" and self._select_clearance_segment(building, start=unit.position) is None:
            return False

        if unit.type == "drone":
            route = [building.position]
        elif unit.type == "clearance":
            segment = self._select_clearance_segment(building, start=unit.position)
            if segment is None:
                return False
            route = self._find_clearance_route(unit.position, segment)
            if route is None:
                return False
            unit.target_road_key = self._segment_key(segment["from"], segment["to"])
        else:
            route = self._find_ground_route(unit.position, building)
            if route is None:
                return False

        unit.target_building_id = building.id
        unit.target_survivor_id = None
        if unit.type != "clearance":
            unit.target_road_key = None
        unit.route = route
        unit.current_segment_start = unit.position
        unit.state = UnitState.MOVING
        unit.needs_assignment = False
        return True

    def _move_unit(self, unit: Unit):
        if not unit.route:
            self._begin_work(unit)
            return

        speed = self._speed_for_unit(unit)
        remaining = self.cfg.delta_time
        while unit.route and remaining > 1e-9:
            target = unit.route[0]
            dx = target[0] - unit.position[0]
            dy = target[1] - unit.position[1]
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                unit.route.pop(0)
                unit.current_segment_start = unit.position
                continue
            weight = self._segment_weight(unit.current_segment_start, target) if unit.type != "drone" else 1.0
            effective_speed = speed / max(weight, 1e-6)
            time_to_target = dist / max(effective_speed, 1e-6)
            if time_to_target <= remaining:
                self.travel_distance_this_step += dist
                unit.travel_distance_m += dist
                unit.position = target
                remaining -= time_to_target
                unit.route.pop(0)
                unit.current_segment_start = unit.position
            else:
                frac = remaining / time_to_target
                moved = dist * frac
                self.travel_distance_this_step += moved
                unit.travel_distance_m += moved
                unit.position = (unit.position[0] + dx * frac, unit.position[1] + dy * frac)
                remaining = 0.0

        if not unit.route:
            building = self.get_building(unit.target_building_id)
            if building is not None and unit.type != "clearance":
                unit.position = building.position
            self._begin_work(unit)

    def _begin_work(self, unit: Unit):
        building = self.get_building(unit.target_building_id)
        if building is None:
            self._set_idle(unit)
            return

        if unit.type == "drone":
            if building.drone_scanned:
                self._set_idle(unit)
                return
            unit.work_timer = max(building.area_m2 / self.cfg.drone_scan_rate_m2_s, self.cfg.delta_time)
        elif unit.type == "search":
            if building.bot_searched:
                self._set_idle(unit)
                return
            unit.work_timer = max(building.area_m2 / self.cfg.bot_search_rate_m2_s, self.cfg.delta_time)
        elif unit.type == "rescue":
            survivor_id = self._select_survivor_to_rescue(building, unit.id)
            if survivor_id is None:
                self._set_idle(unit)
                return
            unit.target_survivor_id = survivor_id
            self.survivors[survivor_id].helper_id = unit.id
        elif unit.type == "medical":
            if building.medical_triaged or self._discovered_rescuable_count(building) <= 0:
                self._set_idle(unit)
                return
            unit.work_timer = max(4.0 + 1.5 * self._discovered_rescuable_count(building), self.cfg.delta_time)
        elif unit.type == "clearance":
            segment = (
                self.road_segment_map.get(unit.target_road_key)
                if unit.target_road_key is not None
                else self._select_clearance_segment(building, start=unit.position)
            )
            if segment is None:
                self._set_idle(unit)
                return
            unit.target_road_key = self._segment_key(segment["from"], segment["to"])
            remaining_fraction = 1.0 - float(segment.get("clearance_progress", 0.0))
            unit.work_timer = max(float(segment["clearance_time"]) * remaining_fraction, self.cfg.delta_time)
        else:
            self._set_idle(unit)
            return

        unit.state = UnitState.WORKING
        unit.needs_assignment = False

    def _work_unit(self, unit: Unit):
        building = self.get_building(unit.target_building_id)
        if building is None:
            self._set_idle(unit)
            return

        if unit.type in ("drone", "search"):
            unit.work_timer -= self.cfg.delta_time
            unit.battery_level = max(
                0.0,
                unit.battery_level
                - self.cfg.battery_drain_rate_for_type.get(unit.type, 1.6) * self.cfg.delta_time,
            )
            if unit.battery_level <= 0.0:
                unit.state = UnitState.RECHARGING
                unit.needs_assignment = False
                return
            if unit.work_timer <= 0.0:
                if unit.type == "drone":
                    building.drone_scanned = True
                    self._mark_survivors_discovered(building, drone_only=True)
                else:
                    building.bot_searched = True
                    building.estimated_trapped_count = float(self._rescuable_count(building))
                    self._mark_survivors_discovered(building, drone_only=False)
                self._set_idle(unit)
            return

        if unit.type == "medical":
            unit.work_timer -= self.cfg.delta_time
            unit.fatigue_level = min(1.0, unit.fatigue_level + self.cfg.fatigue_increase_rate * 0.6 * self.cfg.delta_time)
            if unit.fatigue_level >= 1.0:
                unit.state = UnitState.RESTING
                unit.needs_assignment = False
                return
            if unit.work_timer <= 0.0:
                self._triage_building(building)
                self._set_idle(unit)
            return

        if unit.type == "clearance":
            unit.work_timer -= self.cfg.delta_time
            unit.fatigue_level = min(1.0, unit.fatigue_level + self.cfg.fatigue_increase_rate * 0.8 * self.cfg.delta_time)
            self._update_clearance_progress(unit)
            if unit.fatigue_level >= 1.0 and unit.work_timer > 0.0:
                unit.state = UnitState.RESTING
                unit.needs_assignment = False
                return
            if unit.work_timer <= 0.0:
                self._complete_clearance(unit)
                self._set_idle(unit)
            return

        survivor = self.get_survivor(unit.target_survivor_id)
        if survivor is None or survivor.state != SurvivorState.RESCUABLE or not survivor.discovered:
            self._set_idle(unit)
            return
        survivor.helper_id = unit.id
        survivor.energy = min(1.0, survivor.energy + self.cfg.rescue_rate * self.cfg.delta_time)
        unit.fatigue_level = min(1.0, unit.fatigue_level + self.cfg.fatigue_increase_rate * self.cfg.delta_time)
        if survivor.energy >= 1.0:
            survivor.state = SurvivorState.RESCUED
            survivor.helper_id = None
            survivor.rescued_time = self.current_time
            self.rescued_count += 1
            self._set_idle(unit)
            return
        if unit.fatigue_level >= 1.0:
            survivor.helper_id = None
            unit.state = UnitState.RESTING
            unit.needs_assignment = False

    def _set_idle(self, unit: Unit):
        survivor = self.get_survivor(unit.target_survivor_id)
        if survivor is not None and survivor.helper_id == unit.id:
            survivor.helper_id = None
        unit.state = UnitState.IDLE
        unit.route = []
        unit.current_segment_start = unit.position
        unit.target_building_id = None
        unit.target_survivor_id = None
        unit.target_road_key = None
        unit.work_timer = 0.0
        unit.needs_assignment = True

    # ------------------------------------------------------------------
    # Road routing
    # ------------------------------------------------------------------

    def _find_ground_route(
        self,
        start: Position,
        building: Building,
        allow_blocked: bool = False,
    ) -> Optional[List[Position]]:
        start_node = self._nearest_road_node(start)
        end_node = self._building_road_node(building)
        if start_node is None or end_node is None:
            return None
        dist, prev = self._dijkstra(start_node, use_all=allow_blocked)
        if end_node not in dist:
            return None
        nodes: List[RoadNode] = []
        cur = end_node
        while cur != start_node:
            nodes.append(cur)
            cur = prev[cur]
        nodes.reverse()
        route: List[Position] = []
        start_road_pos = self.road_node_positions[start_node]
        if math.hypot(start[0] - start_road_pos[0], start[1] - start_road_pos[1]) > 1e-6:
            route.append(start_road_pos)
        route.extend(self.road_node_positions[node] for node in nodes)
        route.append(building.position)
        return route

    def _building_road_node(self, building: Building) -> Optional[RoadNode]:
        if building.nearest_road_node is not None and building.nearest_road_node in self.road_node_positions:
            return building.nearest_road_node
        return self._nearest_road_node(building.position)

    def _building_road_node_id(self, building: Building) -> int:
        """Return the building's road node id, or -1 when none is reachable."""

        node = self._building_road_node(building)
        return int(node) if node is not None else -1

    def _ground_target_reachable(
        self,
        start: Position,
        building: Building,
        allow_blocked: bool = False,
    ) -> bool:
        start_node = self._nearest_road_node(start)
        end_node = self._building_road_node(building)
        if start_node is None or end_node is None:
            return False
        dist, _ = self._dijkstra(start_node, use_all=allow_blocked)
        return end_node in dist

    def _road_path_nodes(
        self,
        start_node: RoadNode,
        end_node: RoadNode,
        use_all: bool = False,
    ) -> Optional[List[RoadNode]]:
        dist, prev = self._dijkstra(start_node, use_all=use_all)
        if end_node not in dist:
            return None
        nodes = [end_node]
        cur = end_node
        while cur != start_node:
            cur = prev[cur]
            nodes.append(cur)
        nodes.reverse()
        return nodes

    def _route_to_road_node(
        self,
        start: Position,
        end_node: RoadNode,
        use_all: bool = False,
    ) -> Optional[List[Position]]:
        start_node = self._nearest_road_node(start)
        if start_node is None or end_node not in self.road_node_positions:
            return None
        nodes = self._road_path_nodes(start_node, end_node, use_all=use_all)
        if nodes is None:
            return None
        route: List[Position] = []
        start_road_pos = self.road_node_positions[start_node]
        if math.hypot(start[0] - start_road_pos[0], start[1] - start_road_pos[1]) > 1e-6:
            route.append(start_road_pos)
        route.extend(self.road_node_positions[node] for node in nodes[1:])
        return route

    def _road_cost_to_node(
        self,
        start: Position,
        end_node: RoadNode,
        use_all: bool = False,
    ) -> float:
        start_node = self._nearest_road_node(start)
        if start_node is None or end_node not in self.road_node_positions:
            return self.cfg.unreachable_cost
        dist, _ = self._dijkstra(start_node, use_all=use_all)
        road_cost = dist.get(end_node, self.cfg.unreachable_cost)
        if road_cost >= self.cfg.unreachable_cost:
            return road_cost
        start_pos = self.road_node_positions[start_node]
        connector = math.hypot(start[0] - start_pos[0], start[1] - start_pos[1])
        return float(connector + road_cost)

    def _find_clearance_route(
        self,
        start: Position,
        segment: Dict[str, Any],
    ) -> Optional[List[Position]]:
        endpoints = [segment["from"], segment["to"]]
        endpoints.sort(key=lambda node: self._road_cost_to_node(start, node))
        for node in endpoints:
            route = self._route_to_road_node(start, node)
            if route is not None:
                return route
        return None

    def _clearance_approach_cost(
        self,
        start: Position,
        segment: Dict[str, Any],
    ) -> float:
        return min(
            self._road_cost_to_node(start, segment["from"]),
            self._road_cost_to_node(start, segment["to"]),
        )

    def _road_segment_has_active_clearance(
        self,
        segment_key: Tuple[RoadNode, RoadNode],
        helper_id: Optional[int] = None,
    ) -> bool:
        for unit in self.units:
            if unit.type != "clearance" or unit.id == helper_id:
                continue
            if unit.target_road_key == segment_key and unit.state in (UnitState.MOVING, UnitState.WORKING):
                return True
        return False

    def _route_segment_keys_to_building(
        self,
        building: Building,
        use_all: bool = True,
    ) -> set[Tuple[RoadNode, RoadNode]]:
        if use_all:
            cache_key = (building.id, self.road_network_version)
            cached = self.clearance_route_segment_cache.get(cache_key)
            if cached is not None:
                return cached
        start_node = self._nearest_road_node(self.base)
        end_node = self._building_road_node(building)
        if start_node is None or end_node is None:
            return set()
        nodes = self._road_path_nodes(start_node, end_node, use_all=use_all)
        if nodes is None or len(nodes) < 2:
            return set()
        keys = {self._segment_key(a, b) for a, b in zip(nodes[:-1], nodes[1:])}
        if use_all:
            self.clearance_route_segment_cache[(building.id, self.road_network_version)] = keys
        return keys

    def _ground_cost(self, start: Position, end: Position) -> float:
        start_node = self._nearest_road_node(start)
        end_node = self._nearest_road_node(end)
        if start_node is None or end_node is None:
            return self.cfg.unreachable_cost
        dist, _ = self._dijkstra(start_node)
        road_cost = dist.get(end_node, self.cfg.unreachable_cost)
        if road_cost >= self.cfg.unreachable_cost:
            return road_cost
        start_connector = math.hypot(
            start[0] - self.road_node_positions[start_node][0],
            start[1] - self.road_node_positions[start_node][1],
        )
        end_connector = math.hypot(
            end[0] - self.road_node_positions[end_node][0],
            end[1] - self.road_node_positions[end_node][1],
        )
        return float(road_cost + start_connector + end_connector)

    def _dijkstra(
        self,
        source: RoadNode,
        use_all: bool = False,
    ) -> Tuple[Dict[RoadNode, float], Dict[RoadNode, RoadNode]]:
        dist_cache = self.dist_cache_all if use_all else self.dist_cache
        prev_cache = self.prev_cache_all if use_all else self.prev_cache
        graph_edges = self.road_graph_edges_all if use_all else self.road_graph_edges
        cached = dist_cache.get(source)
        if cached is not None:
            return cached, prev_cache[source]
        dist: Dict[RoadNode, float] = {source: 0.0}
        prev: Dict[RoadNode, RoadNode] = {}
        heap: List[Tuple[float, RoadNode]] = [(0.0, source)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost != dist.get(node, float("inf")):
                continue
            for neighbor, edge_cost in graph_edges.get(node, []):
                new_cost = cost + edge_cost
                if new_cost < dist.get(neighbor, float("inf")):
                    dist[neighbor] = new_cost
                    prev[neighbor] = node
                    heapq.heappush(heap, (new_cost, neighbor))
        dist_cache[source] = dist
        prev_cache[source] = prev
        return dist, prev

    def _build_road_kdtree(self):
        """Build a KD-tree (and coord array fallback) over road-node positions.

        Road-node positions are fixed for an entire episode, so the tree and the
        per-position nearest-node cache only need to be rebuilt when the node set
        itself changes (i.e. on episode reset).
        """

        nodes = list(self.road_node_positions.keys())
        self._road_node_index = nodes
        self._nearest_road_node_cache = {}
        if not nodes:
            self._road_node_coords = np.zeros((0, 2), dtype=np.float64)
            self._road_kdtree = None
            return
        coords = np.array([self.road_node_positions[n] for n in nodes], dtype=np.float64)
        self._road_node_coords = coords
        self._road_kdtree = _cKDTree(coords) if _cKDTree is not None else None

    def _nearest_road_node(self, pos: Position) -> Optional[RoadNode]:
        if not self.road_node_positions:
            return None
        key = (round(float(pos[0]), 3), round(float(pos[1]), 3))
        cached = self._nearest_road_node_cache.get(key)
        if cached is not None:
            return cached
        if not self._road_node_index or len(self._road_node_index) != len(self.road_node_positions):
            # Node set changed without a rebuild; refresh the spatial index.
            self._build_road_kdtree()
        if self._road_kdtree is not None:
            _, idx = self._road_kdtree.query((float(pos[0]), float(pos[1])))
            node = self._road_node_index[int(idx)]
        else:
            coords = self._road_node_coords
            deltas = coords - np.asarray((pos[0], pos[1]), dtype=np.float64)
            node = self._road_node_index[int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))]
        self._nearest_road_node_cache[key] = node
        return node

    def _nearest_node(self, pos: Position, node_positions: Dict[RoadNode, Position]) -> Optional[RoadNode]:
        if not node_positions:
            return None
        if node_positions is self.road_node_positions:
            return self._nearest_road_node(pos)
        return min(
            node_positions,
            key=lambda n: (node_positions[n][0] - pos[0]) ** 2 + (node_positions[n][1] - pos[1]) ** 2,
        )

    def _ensure_node_not_isolated(self, node: RoadNode):
        if self.road_graph_edges.get(node):
            return
        touching = [s for s in self.road_segments if s["from"] == node or s["to"] == node]
        if not touching:
            return
        touching.sort(key=lambda s: float(s["cost"]))
        segment = touching[0]
        segment["blocked"] = False
        segment["capacity"] = self._capacity_from_segment(segment)
        self._update_road_segment_cost(segment)
        self._rebuild_routing_graphs()

    def _segment_key(self, a: RoadNode, b: RoadNode) -> Tuple[RoadNode, RoadNode]:
        return (a, b) if a <= b else (b, a)

    def _position_key(self, pos: Position) -> Tuple[int, int]:
        return int(round(pos[0] * 1000.0)), int(round(pos[1] * 1000.0))

    def _segment_weight(self, start: Position, end: Position) -> float:
        start_node = self.position_to_node.get(self._position_key(start))
        end_node = self.position_to_node.get(self._position_key(end))
        if start_node is None or end_node is None:
            return 1.0
        segment = self.road_segment_map.get(self._segment_key(start_node, end_node))
        return float(segment.get("weight", 1.0)) if segment else 1.0

    # ------------------------------------------------------------------
    # Observation, reward, helpers
    # ------------------------------------------------------------------

    def _get_observation(self) -> Dict[str, np.ndarray]:
        buildings_obs = np.zeros((self.building_target_count, BUILDING_OBS_DIM), dtype=np.float32)
        for building in self.buildings:
            completed = 1.0 if building.bot_searched and not self._building_has_rescuable(building) else 0.0
            discovered = self._discovered_rescuable_count(building)
            rescued_ratio = self._building_rescue_ratio(building)
            uncertainty = self._building_uncertainty(building)
            buildings_obs[building.id] = np.array(
                [
                    building.x,
                    building.y,
                    building.area_m2,
                    building.levels,
                    float(self._building_type_index(building.use_type)),
                    building.vulnerability,
                    float(building.damage_state),
                    building.collapse_prob,
                    building.accessibility,
                    building.estimated_trapped_count,
                    float(discovered),
                    rescued_ratio,
                    float(building.drone_scanned),
                    float(building.bot_searched),
                    float(building.medical_triaged),
                    building.severity,
                    completed,
                    uncertainty,
                ],
                dtype=np.float32,
            )

        roads_obs = np.zeros((self.cfg.max_road_segments_observed, ROAD_OBS_DIM), dtype=np.float32)
        for idx, segment in enumerate(self._observed_road_segments()):
            roads_obs[idx] = np.array(
                [
                    float(segment["length_m"]),
                    float(self._road_type_index(segment.get("road_type", segment.get("highway", "road")))),
                    float(segment.get("lanes", 1.0)),
                    float(segment.get("speed_kph", 20.0)),
                    float(segment.get("damage", 0.0)),
                    float(segment.get("blocked", False)),
                    float(segment.get("clearance_progress", 0.0)),
                    float(segment.get("capacity", 1.0)),
                    float(segment.get("criticality", 0.0)),
                    float(segment.get("cost", 0.0)),
                ],
                dtype=np.float32,
            )

        units_obs = np.zeros((self.max_units, UNIT_OBS_DIM), dtype=np.float32)
        state_index = {state: i for i, state in enumerate(UnitState)}
        for unit in self.units:
            idx = unit.id
            units_obs[idx, 0] = TYPE_TO_INDEX[unit.type]
            units_obs[idx, 1] = unit.position[0]
            units_obs[idx, 2] = unit.position[1]
            units_obs[idx, 3] = float(unit.battery_valid)
            units_obs[idx, 4] = unit.battery_level
            units_obs[idx, 5] = float(unit.fatigue_valid)
            units_obs[idx, 6] = unit.fatigue_level
            units_obs[idx, 7 + state_index[unit.state]] = 1.0
            units_obs[idx, 12] = float(unit.target_building_id if unit.target_building_id is not None else -1)
            units_obs[idx, 13] = unit.work_timer
            units_obs[idx, 14] = self._remaining_route_cost(unit)
            units_obs[idx, 15] = float(unit.target_survivor_id if unit.target_survivor_id is not None else -1)
            units_obs[idx, 16] = float(unit.needs_assignment)

        node_to_node = self._node_distance_observation()

        if self.cfg.normalize_observations:
            extent = max(self.spatial_extent_m, 1.0)
            buildings_obs[:, 0] = np.clip(buildings_obs[:, 0] / extent, 0.0, 1.0)
            buildings_obs[:, 1] = np.clip(buildings_obs[:, 1] / extent, 0.0, 1.0)
            buildings_obs[:, 2] = np.clip(buildings_obs[:, 2] / self.cfg.building_area_norm_m2, 0.0, 1.0)
            buildings_obs[:, 3] = np.clip(buildings_obs[:, 3] / 20.0, 0.0, 1.0)
            buildings_obs[:, 4] = np.clip(buildings_obs[:, 4] / max(len(BUILDING_TYPE_TO_INDEX) - 1, 1), 0.0, 1.0)
            buildings_obs[:, 5] = np.clip(buildings_obs[:, 5] / 1.6, 0.0, 1.0)
            buildings_obs[:, 6] = np.clip(buildings_obs[:, 6] / 4.0, 0.0, 1.0)
            buildings_obs[:, 9] = np.clip(buildings_obs[:, 9] / max(self.survivor_count, 1), 0.0, 1.0)
            buildings_obs[:, 10] = np.clip(buildings_obs[:, 10] / max(self.survivor_count, 1), 0.0, 1.0)
            buildings_obs[:, 15] = np.clip(buildings_obs[:, 15] / 12.0, 0.0, 1.0)

            roads_obs[:, 0] = np.clip(roads_obs[:, 0] / (extent * 0.5), 0.0, 1.0)
            roads_obs[:, 1] = np.clip(roads_obs[:, 1] / max(len(ROAD_TYPE_TO_INDEX) - 1, 1), 0.0, 1.0)
            roads_obs[:, 2] = np.clip(roads_obs[:, 2] / 6.0, 0.0, 1.0)
            roads_obs[:, 3] = np.clip(roads_obs[:, 3] / 80.0, 0.0, 1.0)
            roads_obs[:, 7] = np.clip(roads_obs[:, 7] / 6.0, 0.0, 1.0)
            roads_obs[:, 9] = np.clip(roads_obs[:, 9] / (extent * 2.0), 0.0, 1.0)

            units_obs[:, 0] /= max(len(UNIT_TYPE_ORDER) - 1, 1)
            units_obs[:, 1] = np.clip(units_obs[:, 1] / extent, 0.0, 1.0)
            units_obs[:, 2] = np.clip(units_obs[:, 2] / extent, 0.0, 1.0)
            units_obs[:, 4] /= 100.0
            units_obs[:, 12] = units_obs[:, 12] / max(self.building_target_count, 1)
            units_obs[:, 13] = np.clip(units_obs[:, 13] / 60.0, 0.0, 1.0)
            units_obs[:, 14] = np.clip(units_obs[:, 14] / (extent * 3.0), 0.0, 1.0)
            units_obs[:, 15] = units_obs[:, 15] / max(self.survivor_count, 1)
            node_to_node = np.clip(node_to_node / (extent * 3.0), 0.0, 1.0)

        global_obs = self._global_observation()
        return {
            "buildings": buildings_obs,
            "roads": roads_obs,
            "units": units_obs,
            "node_to_node_dists": node_to_node,
            "time": np.array([self.current_time / self.cfg.max_time], dtype=np.float32)
            if self.cfg.normalize_observations else np.array([self.current_time], dtype=np.float32),
            "rescued": np.array([self.rescued_count / max(self.survivor_count, 1)], dtype=np.float32)
            if self.cfg.normalize_observations else np.array([self.rescued_count], dtype=np.float32),
            "dead": np.array([self.dead_count / max(self.survivor_count, 1)], dtype=np.float32)
            if self.cfg.normalize_observations else np.array([self.dead_count], dtype=np.float32),
            "resources": self._resource_summary() / max(self.max_units, 1)
            if self.cfg.normalize_observations else self._resource_summary(),
            "global": global_obs,
        }

    def _node_distance_observation(self) -> np.ndarray:
        node_count = self.building_target_count + self.max_units
        if self.cfg.full_distance_observations:
            return self._full_node_distance_observation(node_count)
        return self._unit_building_distance_observation(node_count)

    def _empty_node_distance_matrix(self, node_count: int) -> np.ndarray:
        node_to_node = np.full((node_count, node_count), self.cfg.unreachable_cost, dtype=np.float32)
        np.fill_diagonal(node_to_node, 0.0)
        return node_to_node

    def _building_road_nodes_and_connectors(self) -> Tuple[List[Optional[RoadNode]], np.ndarray]:
        building_road_nodes: List[Optional[RoadNode]] = [None] * self.building_target_count
        building_connector_costs = np.zeros(self.building_target_count, dtype=np.float32)
        for building in self.buildings:
            road_node = building.nearest_road_node
            if road_node not in self.road_node_positions:
                road_node = self._nearest_road_node(building.position)
            building_road_nodes[building.id] = road_node
            if road_node is not None:
                road_pos = self.road_node_positions[road_node]
                building_connector_costs[building.id] = math.hypot(
                    building.x - road_pos[0],
                    building.y - road_pos[1],
                )
        return building_road_nodes, building_connector_costs

    def _unit_building_distance_observation(self, node_count: int) -> np.ndarray:
        node_to_node = self._empty_node_distance_matrix(node_count)
        building_road_nodes, building_connector_costs = self._building_road_nodes_and_connectors()

        dijkstra_by_source: Dict[RoadNode, Dict[RoadNode, float]] = {}
        for unit in self.units:
            unit_node_idx = self.building_target_count + unit.id
            if unit.type == "drone":
                ux, uy = unit.position
                for building in self.buildings:
                    dist = math.hypot(ux - building.x, uy - building.y)
                    node_to_node[unit_node_idx, building.id] = float(dist)
                    node_to_node[building.id, unit_node_idx] = float(dist)
                continue

            src_node = self._nearest_road_node(unit.position)
            if src_node is None:
                continue
            if src_node not in dijkstra_by_source:
                dijkstra_by_source[src_node], _ = self._dijkstra(src_node)
            dist_map = dijkstra_by_source[src_node]
            src_pos = self.road_node_positions[src_node]
            src_connector = math.hypot(unit.position[0] - src_pos[0], unit.position[1] - src_pos[1])
            for building in self.buildings:
                dst_node = building_road_nodes[building.id]
                if dst_node is None:
                    continue
                road_dist = dist_map.get(dst_node, self.cfg.unreachable_cost)
                if road_dist >= self.cfg.unreachable_cost:
                    continue
                dist = road_dist + src_connector + float(building_connector_costs[building.id])
                node_to_node[unit_node_idx, building.id] = float(dist)
                node_to_node[building.id, unit_node_idx] = float(dist)
        return node_to_node

    def _full_node_distance_observation(self, node_count: int) -> np.ndarray:
        node_to_node = self._empty_node_distance_matrix(node_count)
        positions: List[Optional[Position]] = [None] * node_count
        types = ["pad"] * node_count
        for building in self.buildings:
            if building.id < self.building_target_count:
                positions[building.id] = building.position
                types[building.id] = "building"
        for unit in self.units:
            node_idx = self.building_target_count + unit.id
            if node_idx < node_count:
                positions[node_idx] = unit.position
                types[node_idx] = unit.type

        road_nodes_for_obs: List[Optional[RoadNode]] = [None] * node_count
        connector_costs: List[float] = [0.0] * node_count
        building_road_nodes, building_connector_costs = self._building_road_nodes_and_connectors()
        for building in self.buildings:
            road_nodes_for_obs[building.id] = building_road_nodes[building.id]
            connector_costs[building.id] = float(building_connector_costs[building.id])
        for unit in self.units:
            node_idx = self.building_target_count + unit.id
            if node_idx >= node_count:
                continue
            road_node = self._nearest_road_node(unit.position)
            road_nodes_for_obs[node_idx] = road_node
            if road_node is not None:
                road_pos = self.road_node_positions[road_node]
                connector_costs[node_idx] = math.hypot(
                    unit.position[0] - road_pos[0],
                    unit.position[1] - road_pos[1],
                )

        dijkstra_by_source: Dict[RoadNode, Dict[RoadNode, float]] = {}
        for i, src in enumerate(positions):
            if src is None:
                continue
            src_node = road_nodes_for_obs[i]
            if types[i] != "drone" and src_node is not None and src_node not in dijkstra_by_source:
                dijkstra_by_source[src_node], _ = self._dijkstra(src_node)
            for j, dst in enumerate(positions):
                if i == j or dst is None:
                    continue
                if types[i] == "drone":
                    dist = math.hypot(src[0] - dst[0], src[1] - dst[1])
                else:
                    dst_node = road_nodes_for_obs[j]
                    if src_node is None or dst_node is None:
                        dist = self.cfg.unreachable_cost
                    else:
                        road_dist = dijkstra_by_source[src_node].get(dst_node, self.cfg.unreachable_cost)
                        if road_dist >= self.cfg.unreachable_cost:
                            dist = self.cfg.unreachable_cost
                        else:
                            dist = road_dist + connector_costs[i] + connector_costs[j]
                node_to_node[i, j] = float(dist)
        return node_to_node

    def _remaining_route_cost(self, unit: Unit) -> float:
        if not unit.route:
            return 0.0
        prev = unit.position
        total = 0.0
        for waypoint in unit.route:
            dist = math.hypot(prev[0] - waypoint[0], prev[1] - waypoint[1])
            weight = 1.0 if unit.type == "drone" else self._segment_weight(prev, waypoint)
            total += dist * weight
            prev = waypoint
        return float(total)

    def _canonical_resource_pool(self) -> Dict[str, int]:
        pool = {unit_type: 0 for unit_type in UNIT_TYPE_ORDER}
        for raw_type, raw_count in self.cfg.resource_pool.items():
            unit_type = TYPE_ALIASES.get(str(raw_type).strip().lower(), str(raw_type).strip().lower())
            if unit_type not in pool:
                continue
            pool[unit_type] += max(0, int(raw_count))
        return pool

    def _observed_road_segments(self) -> List[Dict[str, Any]]:
        ranked = sorted(
            self.road_segments,
            key=lambda s: (
                bool(s.get("blocked", False)),
                float(s.get("damage", 0.0)),
                float(s.get("criticality", 0.0)),
                float(s.get("length_m", 0.0)),
            ),
            reverse=True,
        )
        return ranked[: self.cfg.max_road_segments_observed]

    def _global_observation(self) -> np.ndarray:
        total = max(self.survivor_count, 1)
        values = np.array(
            [
                self.current_time / max(self.cfg.max_time, 1e-6),
                max(self.cfg.max_time - self.current_time, 0.0) / max(self.cfg.max_time, 1e-6),
                self.rescued_count / total,
                self.dead_count / total,
                sum(1 for s in self.survivors if s.discovered) / total,
                self._blocked_road_ratio(),
                sum(1 for b in self.buildings if b.bot_searched) / max(len(self.buildings), 1),
                self._critical_building_coverage(),
            ],
            dtype=np.float32,
        )
        if self.cfg.normalize_observations:
            return np.clip(values, 0.0, 1.0)
        return values

    def _episode_metrics(self) -> Dict[str, Any]:
        total = max(self.survivor_count, 1)
        response_times = [
            float(s.rescued_time)
            for s in self.survivors
            if s.state == SurvivorState.RESCUED and s.rescued_time is not None
        ]
        mean_response_time = float(sum(response_times) / len(response_times)) if response_times else 0.0
        real_hours_per_time_unit = self.cfg.real_hours_per_sim_time_unit
        total_travel = sum(unit.travel_distance_m for unit in self.units)
        return {
            "rescued_count": self.rescued_count,
            "dead_count": self.dead_count,
            "survivor_count": self.survivor_count,
            "rescue_ratio": self.rescued_count / total,
            "alive_ratio": (self.survivor_count - self.dead_count) / total,
            "death_ratio": self.dead_count / total,
            "discovery_ratio": sum(1 for s in self.survivors if s.discovered) / total,
            "mean_response_time": mean_response_time,
            "mean_response_time_hours": mean_response_time * real_hours_per_time_unit,
            "elapsed_time": self.current_time,
            "elapsed_real_hours": self.current_time * real_hours_per_time_unit,
            "episode_real_hours": self.cfg.episode_real_hours,
            "real_hours_per_step": self.cfg.real_hours_per_step,
            "mean_travel_distance": float(total_travel / max(len(self.units), 1)),
            "critical_building_coverage": self._critical_building_coverage(),
            "road_restoration_ratio": self.reopened_road_count / max(self.initial_blocked_road_count, 1),
            "road_clearance_ratio": self.cleared_road_count / max(len(self.road_segments), 1),
            "reopened_road_count": self.reopened_road_count,
            "cleared_road_count": self.cleared_road_count,
            "road_service_gain": self.road_service_gain,
            "blocked_road_ratio": self._blocked_road_ratio(),
            "invalid_assignments": self.invalid_assignments_total,
            "invalid_assignments_this_step": self.invalid_assignments_this_step,
        }

    def _blocked_road_ratio(self) -> float:
        if not self.road_segments:
            return 0.0
        return sum(1 for s in self.road_segments if s.get("blocked", False)) / len(self.road_segments)

    def _critical_building_coverage(self) -> float:
        critical = [b for b in self.buildings if b.damage_state >= 3 or b.collapse_prob >= 0.25]
        if not critical:
            return 1.0
        covered = sum(1 for b in critical if b.drone_scanned or b.bot_searched)
        return covered / len(critical)

    def _discovered_rescuable_count(self, building: Building) -> int:
        return sum(
            1
            for sid in building.occupants
            if self.survivors[sid].state == SurvivorState.RESCUABLE and self.survivors[sid].discovered
        )

    def _rescuable_count(self, building: Building) -> int:
        return sum(1 for sid in building.occupants if self.survivors[sid].state == SurvivorState.RESCUABLE)

    def _building_rescue_ratio(self, building: Building) -> float:
        if not building.occupants:
            return 1.0
        rescued = sum(1 for sid in building.occupants if self.survivors[sid].state == SurvivorState.RESCUED)
        return rescued / len(building.occupants)

    def _building_uncertainty(self, building: Building) -> float:
        if building.bot_searched:
            return 0.05
        if building.drone_scanned:
            return 0.35
        return min(max(0.95 - 0.35 * building.damage, 0.45), 1.0)

    def _triage_building(self, building: Building):
        building.medical_triaged = True
        for sid in building.occupants:
            survivor = self.survivors[sid]
            if survivor.state != SurvivorState.RESCUABLE or not survivor.discovered:
                continue
            survivor.decay_rate *= 0.35
            survivor.energy = min(0.98, survivor.energy + 0.08)

    def _building_clearance_priority(self, building: Building) -> float:
        discovered = self._discovered_rescuable_count(building)
        estimated = max(float(building.estimated_trapped_count), float(discovered))
        critical = 1.0 if building.damage_state >= 3 or building.collapse_prob >= 0.25 else 0.0
        return (
            1.0
            + 0.08 * estimated
            + 0.22 * discovered
            + 0.35 * float(building.damage_state)
            + 1.1 * float(building.collapse_prob)
            + 0.9 * (1.0 - float(building.accessibility))
            + 0.8 * critical
        )

    def _segment_distance_to_building(self, segment: Dict[str, Any], building: Building) -> float:
        u_pos = self.road_node_positions.get(segment["from"])
        v_pos = self.road_node_positions.get(segment["to"])
        if u_pos is None or v_pos is None:
            return float("inf")
        mid = ((u_pos[0] + v_pos[0]) * 0.5, (u_pos[1] + v_pos[1]) * 0.5)
        return min(
            math.hypot(building.x - mid[0], building.y - mid[1]),
            math.hypot(building.x - u_pos[0], building.y - u_pos[1]),
            math.hypot(building.x - v_pos[0], building.y - v_pos[1]),
        )

    def _select_clearance_segment(
        self,
        building: Building,
        start: Optional[Position] = None,
    ) -> Optional[Dict[str, Any]]:
        start_node = self._nearest_road_node(start) if start is not None else None
        cache_key = (building.id, start_node, self.road_network_version)
        if cache_key in self.clearance_selection_cache:
            segment_key = self.clearance_selection_cache[cache_key]
            if segment_key is None:
                return None
            if not self._road_segment_has_active_clearance(segment_key):
                return self.road_segment_map.get(segment_key)

        route_segment_keys = self._route_segment_keys_to_building(building, use_all=True)
        building_priority = self._building_clearance_priority(building)
        best_score = float("-inf")
        best_segment: Optional[Dict[str, Any]] = None
        for segment in self.road_segments:
            if float(segment.get("clearance_progress", 0.0)) >= 1.0:
                continue
            key = self._segment_key(segment["from"], segment["to"])
            if self._road_segment_has_active_clearance(key):
                continue
            on_route = key in route_segment_keys
            dist = self._segment_distance_to_building(segment, building)
            near_building = (
                dist <= 220.0
                or segment["from"] == building.nearest_road_node
                or segment["to"] == building.nearest_road_node
            )
            if not on_route and not near_building:
                continue
            blocked = bool(segment.get("blocked", False))
            damage = float(segment.get("damage", 0.0))
            if not blocked and damage < 0.35:
                continue
            if not blocked and not on_route and damage < 0.50 and building.accessibility >= 0.72:
                continue
            approach_cost = 0.0
            if start is not None:
                approach_cost = self._clearance_approach_cost(start, segment)
                if approach_cost >= self.cfg.unreachable_cost:
                    continue
            normalized_approach = min(approach_cost / max(self.spatial_extent_m * 2.0, 1.0), 1.5)
            score = (
                (4.0 if blocked else 0.0)
                + (2.4 if on_route else 0.0)
                + 1.35 * damage
                + float(segment.get("criticality", 0.0)) * 0.9
                + building_priority * (0.45 if on_route else 0.16)
                - dist / 520.0
                - normalized_approach
            )
            if score > best_score:
                best_score = score
                best_segment = segment
        self.clearance_selection_cache[cache_key] = (
            self._segment_key(best_segment["from"], best_segment["to"]) if best_segment is not None else None
        )
        return best_segment

    def _update_clearance_progress(self, unit: Unit):
        if unit.target_road_key is None:
            return
        segment = self.road_segment_map.get(unit.target_road_key)
        if segment is None:
            return
        clearance_time = max(float(segment.get("clearance_time", self.cfg.delta_time)), self.cfg.delta_time)
        progress = 1.0 - max(unit.work_timer, 0.0) / clearance_time
        segment["clearance_progress"] = float(min(max(segment.get("clearance_progress", 0.0), progress), 1.0))

    def _complete_clearance(self, unit: Unit):
        if unit.target_road_key is None:
            return
        segment = self.road_segment_map.get(unit.target_road_key)
        if segment is None:
            return
        was_blocked = bool(segment.get("blocked", False))
        old_cost = float(segment.get("cost", 0.0))
        already_cleared = bool(segment.get("cleared", False))
        segment["clearance_progress"] = 1.0
        segment["blocked"] = False
        damage = float(segment.get("damage", 0.0))
        segment["damage"] = damage * (0.55 if was_blocked else 0.68)
        segment["capacity"] = self._capacity_from_segment(segment)
        self._update_road_segment_cost(segment)
        if not already_cleared:
            self.cleared_road_count += 1
            segment["cleared"] = True
        self.road_service_gain += max(0.0, old_cost - float(segment.get("cost", old_cost)))
        if was_blocked and segment.get("initially_blocked", False):
            self.reopened_road_count += 1
        self._rebuild_routing_graphs()
        self._update_building_accessibility()

    def _rebuild_routing_graphs(self):
        self.road_graph_edges = {node: [] for node in self.road_node_positions}
        self.road_graph_edges_all = {node: [] for node in self.road_node_positions}
        for segment in self.road_segments:
            u = segment["from"]
            v = segment["to"]
            cost = float(segment["cost"])
            self.road_graph_edges_all[u].append((v, cost))
            self.road_graph_edges_all[v].append((u, cost))
            if not segment.get("blocked", False):
                self.road_graph_edges[u].append((v, cost))
                self.road_graph_edges[v].append((u, cost))
        self.dist_cache = {}
        self.prev_cache = {}
        self.dist_cache_all = {}
        self.prev_cache_all = {}
        self.road_network_version += 1
        self.clearance_selection_cache = {}
        self.clearance_route_segment_cache = {}

    def _update_building_accessibility(self):
        for building in self.buildings:
            route_cost = self._ground_cost(self.base, building.position)
            if route_cost >= self.cfg.unreachable_cost:
                route_score = 0.05
            else:
                route_score = 1.0 / (1.0 + route_cost / max(self.spatial_extent_m * 0.75, 1.0))
            nearby_blockage = self._nearby_blockage_score(building)
            damage_penalty = 1.0 - 0.08 * building.damage_state
            building.accessibility = float(
                min(max(route_score * (1.0 - 0.45 * nearby_blockage) * damage_penalty, 0.0), 1.0)
            )

    def _nearby_blockage_score(self, building: Building) -> float:
        score = 0.0
        for segment in self.road_segments:
            u_pos = self.road_node_positions.get(segment["from"])
            v_pos = self.road_node_positions.get(segment["to"])
            if u_pos is None or v_pos is None:
                continue
            mid = ((u_pos[0] + v_pos[0]) * 0.5, (u_pos[1] + v_pos[1]) * 0.5)
            dist = math.hypot(building.x - mid[0], building.y - mid[1])
            if dist <= 180.0:
                blocked_bonus = 0.45 if segment.get("blocked", False) else 0.0
                score = max(score, (float(segment.get("damage", 0.0)) + blocked_bonus) * math.exp(-dist / 90.0))
        return float(min(max(score, 0.0), 1.0))

    def _building_type_index(self, building_type: str) -> int:
        return BUILDING_TYPE_TO_INDEX.get(self._clean_osm_value(building_type), 0)

    def _road_type_index(self, road_type: Any) -> int:
        return ROAD_TYPE_TO_INDEX.get(self._clean_osm_value(road_type), 0)

    def _base_reward(self, prev_rescued: int, prev_dead: int, ended: bool) -> float:
        """The ground-truth objective reward (MDP reward function).

        This is intentionally minimal: it only credits the actual rescue
        outcome (rescues, deaths, and a terminal bonus on the final
        rescue/alive ratio). All auxiliary shaping lives outside the
        environment in ``scripts.rl.RewardShapingWrapper``, which reads the
        factual per-step signals exposed via ``info["step_facts"]``.
        """

        reward = (self.rescued_count - prev_rescued) * self.cfg.reward_per_rescue
        reward += (self.dead_count - prev_dead) * self.cfg.reward_per_death
        if ended:
            rescue_ratio = self.rescued_count / max(self.survivor_count, 1)
            alive_ratio = (self.survivor_count - self.dead_count) / max(self.survivor_count, 1)
            reward += (1.4 * rescue_ratio + 0.6 * alive_ratio - 0.5) * self.cfg.reward_terminal_scale
        return float(reward)

    def _step_facts(
        self,
        prev_rescued: int,
        prev_dead: int,
        prev_scanned: int,
        prev_searched: int,
        prev_discovered: int,
        prev_triaged: int,
        prev_reopened: int,
        prev_cleared: int,
        ended: bool,
    ) -> Dict[str, Any]:
        """Per-step factual feedback for an external reward shaper.

        The environment never decides how these facts should be weighted; it
        only reports *what happened* this step (event deltas) and a few
        normalized state signals. ``scripts.rl.RewardShapingWrapper`` consumes
        this dict to compute training-time shaping, keeping all reward-design
        knobs in the agent-editable ``scripts/rl.py``.
        """

        total = max(self.survivor_count, 1)
        reopened_delta = self.reopened_road_count - prev_reopened
        cleared_delta = self.cleared_road_count - prev_cleared
        return {
            "rescued_delta": int(self.rescued_count - prev_rescued),
            "dead_delta": int(self.dead_count - prev_dead),
            "new_scans": int(sum(1 for b in self.buildings if b.drone_scanned) - prev_scanned),
            "new_searches": int(sum(1 for b in self.buildings if b.bot_searched) - prev_searched),
            "new_discoveries": int(sum(1 for s in self.survivors if s.discovered) - prev_discovered),
            "new_triaged": int(sum(1 for b in self.buildings if b.medical_triaged) - prev_triaged),
            "reopened_delta": int(reopened_delta),
            "cleared_delta": int(cleared_delta),
            "invalid_assignments": int(self.invalid_assignments_this_step),
            "travel_distance": float(self.travel_distance_this_step),
            "working_units": int(sum(1 for u in self.units if u.state == UnitState.WORKING)),
            "rescue_ratio": float(self.rescued_count / total),
            "alive_ratio": float((self.survivor_count - self.dead_count) / total),
            "ended": bool(ended),
        }

    def _refresh_counts(self):
        self.dead_count = sum(1 for s in self.survivors if s.state == SurvivorState.DEAD)
        self.rescued_count = sum(1 for s in self.survivors if s.state == SurvivorState.RESCUED)
        for building in self.buildings:
            urgent = 0.0
            confirmed = 0
            for sid in building.occupants:
                survivor = self.survivors[sid]
                if survivor.state == SurvivorState.RESCUABLE and survivor.discovered:
                    confirmed += 1
                    urgent += 1.5 if survivor.decay_rate > 0.003 else 1.0 if survivor.decay_rate > 0.001 else 0.6
            building.confirmed_trapped_count = confirmed
            if building.bot_searched:
                building.estimated_trapped_count = float(self._rescuable_count(building))
            building.severity = (
                building.damage_state * 0.8
                + building.collapse_prob * 1.6
                + urgent
                + (1.0 - building.accessibility) * 1.2
            )

    def _resource_summary(self) -> np.ndarray:
        idle = {unit_type: 0 for unit_type in UNIT_TYPE_ORDER}
        for unit in self.units:
            if unit.state == UnitState.IDLE:
                idle[unit.type] += 1
        return np.array([idle[unit_type] for unit_type in UNIT_TYPE_ORDER], dtype=np.float32)

    def _normalize_actions(self, actions: Optional[Sequence[int] | np.ndarray]) -> List[int]:
        if actions is None:
            return [0] * self.max_units
        if np.isscalar(actions):
            vals = [int(actions)]
        else:
            vals = np.asarray(actions, dtype=np.int64).reshape(-1).tolist()
        if len(vals) < self.max_units:
            vals.extend([0] * (self.max_units - len(vals)))
        return [max(0, min(self.building_target_count, int(a))) for a in vals[: self.max_units]]

    def _available_survivor_in_building(self, building: Building, helper_id: int) -> bool:
        for sid in building.occupants:
            survivor = self.survivors[sid]
            if survivor.state == SurvivorState.RESCUABLE and survivor.discovered:
                if survivor.helper_id is None or survivor.helper_id == helper_id:
                    return True
        return False

    def _select_survivor_to_rescue(self, building: Building, helper_id: int) -> Optional[int]:
        candidates = []
        for sid in building.occupants:
            survivor = self.survivors[sid]
            if survivor.state != SurvivorState.RESCUABLE or not survivor.discovered:
                continue
            if survivor.helper_id is not None and survivor.helper_id != helper_id:
                continue
            candidates.append((survivor.energy, sid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def _mark_survivors_discovered(self, building: Building, drone_only: bool):
        for sid in building.occupants:
            survivor = self.survivors[sid]
            if drone_only and not survivor.drone_detectable:
                continue
            if not survivor.discovered:
                survivor.discovered_time = self.current_time
            survivor.discovered = True
        building.confirmed_trapped_count = self._discovered_rescuable_count(building)

    def _building_has_rescuable(self, building: Building) -> bool:
        return any(self.survivors[sid].state == SurvivorState.RESCUABLE for sid in building.occupants)

    def _speed_for_unit(self, unit: Unit) -> float:
        if unit.type == "drone":
            return self.cfg.drone_moving_speed
        if unit.type == "search":
            return self.cfg.bot_moving_speed
        if unit.type == "medical":
            return self.cfg.rescue_moving_speed * 1.05
        if unit.type == "clearance":
            return self.cfg.rescue_moving_speed * 0.85
        return self.cfg.rescue_moving_speed

    def get_building(self, building_id: Optional[int]) -> Optional[Building]:
        if building_id is None:
            return None
        if 0 <= building_id < len(self.buildings):
            return self.buildings[building_id]
        return None

    def get_survivor(self, survivor_id: Optional[int]) -> Optional[Survivor]:
        if survivor_id is None:
            return None
        if 0 <= survivor_id < len(self.survivors):
            return self.survivors[survivor_id]
        return None

    def render(self):
        return None

    # ------------------------------------------------------------------
    # Domain heuristics
    # ------------------------------------------------------------------

    def _sample_survivor_counts_by_building(self) -> List[int]:
        if not self.buildings:
            return []
        max_survivors = max(0, int(self.cfg.survivor_count))
        if max_survivors == 0:
            return [0 for _ in self.buildings]

        expected_counts = []
        trapped_rate = {0: 0.004, 1: 0.012, 2: 0.035, 3: 0.085, 4: 0.155}
        for building in self.buildings:
            rate = trapped_rate.get(building.damage_state, 0.03)
            exposure_expected = building.occupancy * rate * (0.7 + building.damage * 0.8)
            estimate_expected = max(float(building.estimated_trapped_count), 0.0)
            expected = 0.55 * exposure_expected + 0.45 * estimate_expected
            expected *= (0.65 + 0.35 * building.vulnerability) * (0.85 + building.collapse_prob)
            expected_counts.append(min(max(expected, 0.0), float(max(building.occupancy, 1))))

        expected_total = sum(expected_counts)
        if expected_total <= 1e-9:
            counts = [0 for _ in self.buildings]
            most_damaged = max(range(len(self.buildings)), key=lambda idx: self.buildings[idx].damage)
            counts[most_damaged] = 1
            return counts

        scenario_noise = 0.85 + 0.30 * self.rng.random()
        target_total = int(round(expected_total * scenario_noise))
        target_total = min(max_survivors, max(1, target_total))
        counts = [0 for _ in self.buildings]
        active = {idx for idx, expected in enumerate(expected_counts) if expected > 0.0}
        for _ in range(target_total):
            total = sum(expected_counts[idx] for idx in active)
            if total <= 1e-9:
                break
            target = self.rng.random() * total
            running = 0.0
            selected = None
            for idx in sorted(active):
                weight = expected_counts[idx]
                running += weight
                if running >= target:
                    selected = idx
                    break
            if selected is None:
                selected = next(iter(active))
            counts[selected] += 1
            if counts[selected] >= max(self.buildings[selected].occupancy, 1):
                active.remove(selected)
        return counts

    def _sample_injury(self, building: Building) -> Tuple[str, float, float]:
        severe_prob = min(0.07 + 0.12 * building.damage_state + 0.24 * building.collapse_prob, 0.82)
        moderate_prob = min(0.24 + 0.07 * building.damage_state + 0.10 * building.damage, 0.70)
        if severe_prob + moderate_prob > 0.95:
            moderate_prob = max(0.0, 0.95 - severe_prob)
        roll = self.rng.random()
        if roll < severe_prob:
            return "severe", 0.3, self.cfg.survivor_decay_severe
        if roll < severe_prob + moderate_prob:
            return "moderate", 0.6, self.cfg.survivor_decay_moderate
        return "mild", 0.9, self.cfg.survivor_decay_mild

    def _drone_detectability(self, building: Building) -> float:
        use_bonus = 0.08 if building.use_type in ("school", "university", "hospital") else 0.0
        damage_penalty = 0.12 * building.damage_state + 0.25 * building.collapse_prob
        area_bonus = min(math.sqrt(max(building.area_m2, 1.0)) / 250.0, 0.12)
        return float(min(max(0.82 + use_bonus + area_bonus - damage_penalty, 0.25), 0.95))

    def _estimate_initial_trapped(self, occupancy: int, damage_state: int, damage: float) -> float:
        trapped_rate = {0: 0.004, 1: 0.012, 2: 0.035, 3: 0.085, 4: 0.155}
        noise = 0.75 + self.rng.random() * 0.65
        return float(max(0.0, occupancy * trapped_rate.get(damage_state, 0.03) * (0.7 + damage) * noise))

    def _scenario_intensity_factor(self) -> float:
        scenario = self.cfg.disaster_scenario.strip().lower()
        if scenario == "random":
            scenario = self.rng.choice(["mild", "medium", "severe", "extreme"])
        return {
            "mild": 0.72,
            "medium": 1.00,
            "severe": 1.18,
            "extreme": 1.35,
        }.get(scenario, 1.0)

    def _damage_state_from_score(self, damage: float) -> int:
        if damage < 0.18:
            return 0
        if damage < 0.35:
            return 1
        if damage < 0.55:
            return 2
        if damage < 0.76:
            return 3
        return 4

    def _collapse_probability(self, damage: float, damage_state: int, vulnerability: float) -> float:
        base = [0.0, 0.01, 0.04, 0.18, 0.48][max(0, min(damage_state, 4))]
        extra = max(damage - 0.70, 0.0) * 0.9 + max(vulnerability - 1.0, 0.0) * 0.08
        return float(min(max(base + extra, 0.0), 0.92))

    def _clearance_time(self, edge: OSMRoadEdge, damage: float, blocked: bool) -> float:
        # Emergency clearance opens a usable lane, not a full civil repair.
        # Convert rough field hours to compressed simulator steps.
        base_hours = 0.8 + edge.length_m / 90.0
        damage_factor = 1.0 + 1.4 * damage
        blocked_factor = 1.55 if blocked else 0.75
        real_hours = base_hours * damage_factor * blocked_factor
        steps = real_hours / max(self.cfg.real_hours_per_step, 1e-6)
        return float(max(self.cfg.delta_time, steps))

    def _road_capacity(self, edge: OSMRoadEdge, damage: float, blocked: bool) -> float:
        if blocked:
            return 0.0
        return float(max(edge.lanes, 1.0) * max(0.15, 1.0 - 0.75 * damage))

    def _capacity_from_segment(self, segment: Dict[str, Any]) -> float:
        if segment.get("blocked", False):
            return 0.0
        lanes = max(float(segment.get("lanes", 1.0)), 1.0)
        damage = float(segment.get("damage", 0.0))
        return float(lanes * max(0.15, 1.0 - 0.75 * damage))

    def _road_criticality(self, edge: OSMRoadEdge) -> float:
        highway_score = {
            "motorway": 1.0,
            "trunk": 0.95,
            "primary": 0.88,
            "secondary": 0.72,
            "tertiary": 0.58,
            "residential": 0.36,
            "service": 0.24,
            "unclassified": 0.32,
            "road": 0.32,
        }.get(edge.highway, 0.30)
        return float(min(max(highway_score + 0.04 * max(edge.lanes - 1.0, 0.0), 0.0), 1.0))

    def _update_road_segment_cost(self, segment: Dict[str, Any]):
        length = float(segment.get("length_m", 1.0))
        speed_kph = max(float(segment.get("speed_kph", 20.0)), 5.0)
        damage = float(segment.get("damage", 0.0))
        blocked = bool(segment.get("blocked", False))
        speed_factor = max(1.0, 30.0 / speed_kph)
        damage_factor = 1.0 + damage * 3.0
        blocked_factor = 6.0 if blocked else 1.0
        cost = max(length, length * speed_factor * damage_factor * blocked_factor)
        direct = max(length, 1.0)
        segment["cost"] = float(cost)
        segment["weight"] = float(max(1.0, cost / direct))

    def _synthetic_edge(
        self,
        u: RoadNode,
        v: RoadNode,
        node_positions: Dict[RoadNode, Position],
        gx: int,
        gy: int,
        grid_size: int,
    ) -> OSMRoadEdge:
        u_pos = node_positions[u]
        v_pos = node_positions[v]
        center_band = grid_size // 2
        if gx == center_band or gy == center_band:
            highway, lanes, speed = "primary", 4.0, 45.0
        elif gx % 4 == 0 or gy % 4 == 0:
            highway, lanes, speed = "secondary", 3.0, 35.0
        else:
            highway, lanes, speed = "residential", 1.0, 22.0
        return OSMRoadEdge(
            u=u,
            v=v,
            length_m=max(math.hypot(u_pos[0] - v_pos[0], u_pos[1] - v_pos[1]), 1.0),
            highway=highway,
            lanes=lanes,
            speed_kph=speed,
        )

    def _synthetic_area_for_type(self, building_type: str, rng: random.Random) -> float:
        ranges = {
            "hospital": (1200.0, 4200.0),
            "school": (900.0, 3200.0),
            "university": (1000.0, 5000.0),
            "commercial": (450.0, 2200.0),
            "office": (350.0, 1800.0),
            "retail": (180.0, 900.0),
            "dormitory": (500.0, 2200.0),
            "apartments": (260.0, 1600.0),
            "residential": (120.0, 850.0),
        }
        low, high = ranges.get(building_type, (120.0, 900.0))
        return rng.uniform(low, high)

    def _synthetic_levels_for_type(self, building_type: str, rng: random.Random) -> float:
        ranges = {
            "hospital": (4, 12),
            "school": (3, 7),
            "university": (4, 12),
            "commercial": (2, 8),
            "office": (4, 16),
            "retail": (1, 4),
            "dormitory": (5, 12),
            "apartments": (5, 18),
            "residential": (2, 8),
        }
        low, high = ranges.get(building_type, (1, 6))
        return float(rng.randint(low, high))

    def _structure_for_type(self, building_type: str, rng: random.Random) -> str:
        if building_type in ("hospital", "office", "university"):
            return rng.choices(["reinforced_concrete", "frame"], weights=[4, 3], k=1)[0]
        if building_type in ("residential", "apartments", "dormitory"):
            return rng.choices(["masonry", "reinforced_concrete", "frame"], weights=[4, 4, 2], k=1)[0]
        return rng.choices(["masonry", "frame", "unknown"], weights=[3, 4, 1], k=1)[0]

    def _square_footprint(self, center: Position, area_m2: float) -> Tuple[Tuple[Position, ...], ...]:
        half = math.sqrt(max(area_m2, 1.0)) * 0.5
        x, y = center
        return (((x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half), (x - half, y - half)),)

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        if value is None:
            return default
        if isinstance(value, (list, tuple)):
            value = value[0] if value else default
        try:
            number = float(value)
            return number if math.isfinite(number) else default
        except (TypeError, ValueError):
            text = str(value).strip().lower().replace(";", ",")
            token = text.split(",")[0].split()[0] if text else ""
            cleaned = "".join(ch for ch in token if ch.isdigit() or ch in ".-")
            try:
                number = float(cleaned) if cleaned else default
                return number if math.isfinite(number) else default
            except ValueError:
                return default

    def _road_endpoint_from_json(self, road: Dict[str, Any], prefix: str, scale: float) -> Optional[Position]:
        candidates = [
            (f"{prefix}_x", f"{prefix}_y"),
            (f"{prefix}x", f"{prefix}y"),
            ("x1", "y1") if prefix == "u" else ("x2", "y2"),
            ("from_x", "from_y") if prefix == "u" else ("to_x", "to_y"),
        ]
        for x_key, y_key in candidates:
            if x_key in road and y_key in road:
                return self._safe_float(road[x_key]) * scale, self._safe_float(road[y_key]) * scale
        return None

    def _fallback_json_node_layout(
        self,
        data: Dict[str, Any],
        roads: List[Dict[str, Any]],
        scale: float,
    ) -> Tuple[Dict[RoadNode, Position], Dict[Any, RoadNode]]:
        raw_ids: List[Any] = []
        for idx, road in enumerate(roads):
            raw_ids.append(road.get("u", road.get("from", road.get("source", idx * 2))))
            raw_ids.append(road.get("v", road.get("to", road.get("target", idx * 2 + 1))))
        if not raw_ids:
            raw_ids = list(range(max(5, min(20, len(data.get("buildings", [])) + 4))))
        unique_raw_ids = []
        for raw_id in raw_ids:
            if raw_id not in unique_raw_ids:
                unique_raw_ids.append(raw_id)

        building_positions = [
            (
                self._safe_float(b.get("x", 0.0)) * scale,
                self._safe_float(b.get("y", b.get("z", 0.0))) * scale,
            )
            for b in data.get("buildings", [])
        ]
        if building_positions:
            cx = sum(p[0] for p in building_positions) / len(building_positions)
            cy = sum(p[1] for p in building_positions) / len(building_positions)
            radius = max(
                max(math.hypot(p[0] - cx, p[1] - cy) for p in building_positions),
                250.0,
            )
        else:
            cx, cy, radius = 500.0, 500.0, 500.0

        raw_to_node: Dict[Any, RoadNode] = {}
        node_positions: Dict[RoadNode, Position] = {}
        n = len(unique_raw_ids)
        for idx, raw_id in enumerate(unique_raw_ids):
            theta = math.tau * idx / max(n, 1)
            raw_to_node[raw_id] = idx
            node_positions[idx] = (cx + math.cos(theta) * radius, cy + math.sin(theta) * radius)
        return node_positions, raw_to_node

    def _connect_json_nodes(self, node_positions: Dict[RoadNode, Position]) -> List[OSMRoadEdge]:
        nodes = list(node_positions)
        if len(nodes) < 2:
            return []
        edge_keys = set()
        edges: List[OSMRoadEdge] = []
        for u in nodes:
            nearest = sorted(
                (v for v in nodes if v != u),
                key=lambda v: (
                    node_positions[u][0] - node_positions[v][0]
                ) ** 2
                + (node_positions[u][1] - node_positions[v][1]) ** 2,
            )[:2]
            for v in nearest:
                key = self._segment_key(u, v)
                if key in edge_keys:
                    continue
                edge_keys.add(key)
                u_pos = node_positions[u]
                v_pos = node_positions[v]
                edges.append(
                    OSMRoadEdge(
                        u=u,
                        v=v,
                        length_m=max(math.hypot(u_pos[0] - v_pos[0], u_pos[1] - v_pos[1]), 1.0),
                        highway="road",
                        lanes=1.0,
                        speed_kph=25.0,
                    )
                )
        return edges

    def _json_footprint(
        self,
        raw: Dict[str, Any],
        center: Position,
        area_m2: float,
        scale: float,
    ) -> Tuple[Tuple[Position, ...], ...]:
        footprint = raw.get("footprint", raw.get("footprint_xy"))
        if not footprint:
            return self._square_footprint(center, area_m2)
        rings_raw = footprint
        if rings_raw and isinstance(rings_raw[0], (int, float)):
            return self._square_footprint(center, area_m2)
        if rings_raw and rings_raw and isinstance(rings_raw[0][0], (int, float)):
            rings_raw = [rings_raw]
        rings: List[Tuple[Position, ...]] = []
        for ring in rings_raw:
            coords = tuple((self._safe_float(p[0]) * scale, self._safe_float(p[1]) * scale) for p in ring)
            if len(coords) >= 3:
                if coords[0] != coords[-1]:
                    coords = coords + (coords[0],)
                rings.append(coords)
        return tuple(rings) if rings else self._square_footprint(center, area_m2)

    def _json_base(self, data: Dict[str, Any], scale: float) -> Optional[Position]:
        base = data.get("base")
        if base is None:
            bases = data.get("bases", [])
            base = bases[0] if bases else None
        if not base:
            return None
        return (
            self._safe_float(base.get("x", base.get("lon", 0.0))) * scale,
            self._safe_float(base.get("y", base.get("z", base.get("lat", 0.0)))) * scale,
        )

    def _vulnerability_from_class(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        text = self._clean_osm_value(value)
        return {
            "low": 0.78,
            "medium": 1.00,
            "moderate": 1.00,
            "high": 1.18,
            "very_high": 1.32,
            "extreme": 1.42,
        }.get(text)

    def _estimate_population(self, building: OSMBuildingFootprint) -> float:
        if building.occupancy_hint is not None:
            return float(max(building.occupancy_hint, 1))
        use_factor = {
            "apartments": 0.035,
            "residential": 0.032,
            "dormitory": 0.060,
            "school": 0.045,
            "university": 0.040,
            "college": 0.040,
            "hospital": 0.035,
            "commercial": 0.028,
            "retail": 0.026,
            "office": 0.024,
            "yes": 0.020,
        }.get(building.building_type, 0.018)
        return max(1.0, building.area_m2 * max(building.levels, 1.0) * use_factor)

    def _building_vulnerability(self, building_type: str, structure_type: str = "unknown") -> float:
        use_factor = {
            "apartments": 1.10,
            "residential": 1.05,
            "dormitory": 1.08,
            "school": 0.95,
            "university": 0.92,
            "college": 0.92,
            "hospital": 0.82,
            "commercial": 1.02,
            "industrial": 1.15,
            "garage": 0.70,
            "yes": 1.00,
        }.get(building_type, 1.0)
        structure_factor = {
            "masonry": 1.18,
            "brick": 1.16,
            "wood": 1.08,
            "frame": 0.96,
            "reinforced_concrete": 0.88,
            "steel": 0.82,
            "unknown": 1.0,
        }.get(structure_type, 1.0)
        return float(use_factor * structure_factor)

    def _road_vulnerability(self, highway: str) -> float:
        return {
            "motorway": 0.65,
            "trunk": 0.70,
            "primary": 0.78,
            "secondary": 0.85,
            "tertiary": 0.92,
            "residential": 1.00,
            "service": 1.08,
            "unclassified": 1.00,
        }.get(highway, 1.0)

    def _clean_osm_value(self, value: Any) -> str:
        if value is None:
            return "unknown"
        if isinstance(value, (list, tuple)):
            value = value[0] if value else "unknown"
        text = str(value).strip().lower()
        return text if text and text != "nan" else "unknown"

    def _building_levels_from_source(self, value: Any, building_type: str, stable_key: Any) -> float:
        parsed = self._safe_float(value, float("nan"))
        if math.isfinite(parsed) and parsed >= 1.0:
            return float(max(round(parsed), 1))

        btype = self._clean_osm_value(building_type)
        low, high = {
            "hospital": (4, 12),
            "school": (2, 6),
            "university": (3, 10),
            "college": (3, 10),
            "dormitory": (5, 14),
            "apartments": (5, 18),
            "residential": (2, 8),
            "commercial": (2, 10),
            "retail": (1, 4),
            "office": (4, 16),
            "industrial": (1, 4),
            "garage": (1, 2),
            "yes": (1, 6),
            "unknown": (1, 5),
        }.get(btype, (1, 5))
        seed_text = f"{btype}|{stable_key}"
        seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16)
        return float(random.Random(seed).randint(low, high))

    def _parse_levels(self, value: Any) -> float:
        return max(self._safe_float(value, 1.0), 1.0)

    def _edge_length_m(self, data: Dict[str, Any], u_pos: Position, v_pos: Position) -> float:
        try:
            length = float(data.get("length", 0.0))
        except (TypeError, ValueError):
            length = 0.0
        return length if length > 0.0 else max(math.hypot(u_pos[0] - v_pos[0], u_pos[1] - v_pos[1]), 1.0)


class ActionMaskInfoWrapper(gym.Wrapper):
    """Expose action masks through ``info`` for algorithms that read masks there."""

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return observation, self._with_action_mask(info)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, self._with_action_mask(info)

    def action_masks(self) -> np.ndarray:
        return np.asarray(self.env.action_masks(), dtype=bool)

    def get_action_mask(self, flat: bool = True) -> np.ndarray:
        mask = self.action_masks()
        if flat:
            return mask
        env = self.unwrapped
        return mask.reshape(env.max_units, env.action_dim_per_unit)

    def _with_action_mask(self, info: Mapping[str, Any]) -> Dict[str, Any]:
        updated = dict(info)
        flat_mask = self.action_masks()
        env = self.unwrapped
        updated["action_mask"] = flat_mask.reshape(env.max_units, env.action_dim_per_unit)
        updated["action_mask_flat"] = flat_mask
        return updated


class ActionMaskObservationWrapper(gym.ObservationWrapper):
    """Add a flat ``action_mask`` key beside the original observation."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        mask_size = int(np.sum(self.action_space.nvec))
        self.observation_space = spaces.Dict(
            {
                "observation": env.observation_space,
                "action_mask": spaces.Box(0, 1, shape=(mask_size,), dtype=np.int8),
            }
        )

    def observation(self, observation):
        return {
            "observation": observation,
            "action_mask": self.action_masks().astype(np.int8),
        }

    def action_masks(self) -> np.ndarray:
        return np.asarray(self.env.action_masks(), dtype=bool)

    def get_action_mask(self, flat: bool = True) -> np.ndarray:
        mask = self.action_masks()
        if flat:
            return mask
        env = self.unwrapped
        return mask.reshape(env.max_units, env.action_dim_per_unit)


class FlatObservationWrapper(gym.ObservationWrapper):
    """Flatten dict observations into a single float32 Box."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._source_observation_space = env.observation_space
        flat_space = spaces.utils.flatten_space(self._source_observation_space)
        self.observation_space = spaces.Box(
            low=np.asarray(flat_space.low, dtype=np.float32),
            high=np.asarray(flat_space.high, dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        flat = spaces.utils.flatten(self._source_observation_space, observation)
        return np.asarray(flat, dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        return np.asarray(self.env.action_masks(), dtype=bool)

    def get_action_mask(self, flat: bool = True) -> np.ndarray:
        mask = self.action_masks()
        if flat:
            return mask
        env = self.unwrapped
        return mask.reshape(env.max_units, env.action_dim_per_unit)


def make_env(
    env_cfg: Optional[EnvConfig | Mapping[str, Any]] = None,
    *,
    seed: Optional[int] = None,
    render_mode: Optional[str] = None,
    full_distance_observations: Optional[bool] = None,
    fast_observations: Optional[bool] = None,
    flat_observation: bool = False,
    action_mask_in_observation: bool = False,
    include_action_mask_in_info: bool = False,
) -> gym.Env:
    """Create a configured quake-rescue environment with optional adapters."""

    cfg = _coerce_env_config(env_cfg, seed=seed)
    if full_distance_observations is not None:
        cfg.full_distance_observations = bool(full_distance_observations)
        cfg.fast_observations = not cfg.full_distance_observations
    elif fast_observations is not None:
        cfg.fast_observations = bool(fast_observations)
        cfg.full_distance_observations = not cfg.fast_observations
    env: gym.Env = QuakeRescueEnv(cfg, render_mode=render_mode)
    if action_mask_in_observation:
        env = ActionMaskObservationWrapper(env)
    if flat_observation:
        env = FlatObservationWrapper(env)
    if include_action_mask_in_info:
        env = ActionMaskInfoWrapper(env)
    return env


def register_env(env_id: str = ENV_ID) -> str:
    """Register the environment with Gymnasium and return the registered id."""

    from gymnasium.envs.registration import registry

    if env_id not in registry:
        gym.register(id=env_id, entry_point="quake_rescue_env:QuakeRescueEnv")
    return env_id


__all__ = [
    "ActionMaskInfoWrapper",
    "ActionMaskObservationWrapper",
    "DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILE",
    "DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_FILENAME",
    "DEFAULT_HIT_FIRST_CAMPUS_SCENARIO_NAME",
    "DEFAULT_SCENARIO_MODE",
    "ENV_ID",
    "EnvConfig",
    "FlatObservationWrapper",
    "QuakeRescueEnv",
    "QuakeRescueEnvSpec",
    "Building",
    "Survivor",
    "Unit",
    "ScenarioLoader",
    "SurvivorState",
    "UnitState",
    "UNIT_OBS_DIM",
    "BUILDING_OBS_DIM",
    "ROAD_OBS_DIM",
    "GLOBAL_OBS_DIM",
    "RESOURCE_OBS_DIM",
    "NUM_UNIT_STATES",
    "make_env",
    "register_env",
]
