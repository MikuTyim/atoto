"""Physics, platform graph, planner and navigator FSM tests (fake HID layer)."""

from __future__ import annotations

import time
import unittest

from map_data.map_loader import MapData, MapLoader, Platform, Portal, Rope
from navigation.navigator import NavObservation, NavState, NavigatorConfig, PlatformNavigator
from navigation.path_planner import PathPlanner
from navigation.physics import PhysicsProfile
from navigation.platform_graph import EdgeKind, PlatformGraph


class FakeActions:
    """Minimal CharacterActions stand-in that records intents."""

    def __init__(self) -> None:
        self.override_active = False
        self.human_paused = False
        self.direction = 0
        self.held: set[str] = set()
        self.events: list[tuple] = []
        self.keys_tapped: list[str] = []

    def set_direction(self, direction: int) -> bool:
        self.direction = int(direction)
        self.events.append(("direction", int(direction)))
        return True

    def key_down(self, action: str, **_kwargs) -> bool:
        self.held.add(action)
        self.events.append(("down", action))
        return True

    def key_up(self, action: str, **_kwargs) -> bool:
        self.held.discard(action)
        self.events.append(("up", action))
        return True

    def tap_key(self, action: str, duration_s: float = 0.03, *, settle_s: float = 0.0, **_kwargs) -> bool:
        self.keys_tapped.append(action)
        self.events.append(("tap", action))
        return True

    def press_combo(self, sequence, **_kwargs) -> bool:
        self.events.append(("combo", tuple(sequence)))
        for state, action in sequence:
            if state == "down":
                self.held.add(action)
            else:
                self.held.discard(action)
        return True

    @property
    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.held))

    def wait_interruptible(self, duration_s: float) -> bool:
        return False

    def release_all(self, **_kwargs) -> bool:
        self.held.clear()
        self.direction = 0
        self.events.append(("release_all",))
        return True


def build_map() -> MapData:
    platforms = (
        Platform(id=0, x1=0, y1=400, x2=400, y2=400),
        Platform(id=1, x1=460, y1=400, x2=800, y2=400),
        Platform(id=2, x1=200, y1=250, x2=600, y2=250),
        Platform(id=3, x1=1000, y1=520, x2=1040, y2=520),  # narrow ledge
    )
    ropes = (
        Rope(id=0, x=300, y1=250, y2=400, kind="ladder"),
        Rope(id=1, x=1020, y1=520, y2=900, kind="rope"),
    )
    portals = (
        Portal(name="out00", type=2, x=780, y=400, target_map="200", target_portal="in00"),
        Portal(name="up01", type=2, x=560, y=250, target_portal="down01"),
        Portal(name="down01", type=2, x=150, y=400),
    )
    return MapData(map_id="100", name="test", platforms=platforms, ropes=ropes, portals=portals)


class PhysicsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.physics = PhysicsProfile.from_json("config/physics_profile.json")

    def test_derived_quantities(self) -> None:
        self.assertAlmostEqual(self.physics.jump_height, 555.0 ** 2 / (2 * 2000.0), places=3)
        self.assertGreater(self.physics.jump_reach_x, 40.0)
        self.assertAlmostEqual(self.physics.walk_speed_px, 125.0, places=3)

    def test_speed_percentage_scaling(self) -> None:
        fast = self.physics.with_speed_pct(160)
        self.assertAlmostEqual(fast.walk_speed_px, 200.0, places=3)
        clamped = self.physics.with_speed_pct(400)
        self.assertEqual(clamped.character_speed_pct, 200.0)

    def test_reachability(self) -> None:
        self.assertTrue(self.physics.can_jump_up(60.0, 10.0))
        self.assertFalse(self.physics.can_jump_up(200.0, 10.0))
        self.assertFalse(self.physics.can_jump_up(40.0, 60.0))
        self.assertTrue(self.physics.can_drop(120.0, 30.0))
        self.assertFalse(self.physics.can_drop(120.0, 2000.0))

    def test_effective_wx_compensates_lag(self) -> None:
        self.assertAlmostEqual(self.physics.effective_wx(100.0, 250.0), 100.0 + 250.0 * self.physics.obs_lag_sec)

    def test_teleport_span_scaling(self) -> None:
        self.assertAlmostEqual(self.physics.teleport_span("x", skill_pct=120.0), self.physics.teleport_dist_x * 1.2)


class GraphTest(unittest.TestCase):
    def setUp(self) -> None:
        self.physics = PhysicsProfile()
        self.map_data = build_map()
        self.graph = PlatformGraph(self.map_data, self.physics)

    def test_edge_kinds_are_platform_agnostic(self) -> None:
        kinds = {edge.kind for edge in self.graph.all_edges()}
        self.assertIn(EdgeKind.JUMP_SIDE, kinds)
        self.assertIn(EdgeKind.CLIMB, kinds)
        self.assertIn(EdgeKind.PORTAL, kinds)
        self.assertIn(EdgeKind.TELEPORT_SIDE, kinds)

    def test_walk_edges_for_touching_platforms(self) -> None:
        walk_map = MapData(
            map_id="w",
            platforms=(Platform(id=0, x1=0, y1=300, x2=200, y2=300), Platform(id=1, x1=200, y1=300, x2=400, y2=300)),
        )
        graph = PlatformGraph(walk_map, self.physics, enable_teleport=False, enable_portals=False)
        self.assertTrue(any(edge.kind is EdgeKind.WALK for edge in graph.edges_from(0)))

    def test_climb_edge_carries_rope_id(self) -> None:
        climbs = [edge for edge in self.graph.all_edges() if edge.kind is EdgeKind.CLIMB]
        self.assertTrue(climbs)
        self.assertTrue(all(edge.rope_id is not None for edge in climbs))

    def test_reachable_set_and_stats(self) -> None:
        reachable = self.graph.reachable_from(0)
        self.assertIn(2, reachable)
        stats = self.graph.stats()
        self.assertEqual(stats["platforms"], 4)
        self.assertGreater(stats["edges"], 0)

    def test_sloped_platform_interpolation(self) -> None:
        sloped = Platform(id=0, x1=0, y1=600, x2=100, y2=500, segments=((0, 600, 100, 500),))
        self.assertAlmostEqual(sloped.y_at(50), 550.0, places=3)
        self.assertAlmostEqual(sloped.y_at(-20), 600.0, places=3)


class PlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.map_data = build_map()
        self.graph = PlatformGraph(self.map_data, PhysicsProfile())
        self.planner = PathPlanner(self.graph, PhysicsProfile())

    def test_plan_reaches_upper_platform(self) -> None:
        result = self.planner.plan(0, 100.0, 2, 500.0)
        self.assertTrue(result.reached)
        self.assertTrue(result.edges)
        self.assertGreater(result.total_cost, 0.0)

    def test_same_platform_returns_empty_path(self) -> None:
        result = self.planner.plan(0, 100.0, 0, 300.0)
        self.assertTrue(result.reached)
        self.assertEqual(result.edges, ())

    def test_unknown_platform_is_reported(self) -> None:
        result = self.planner.plan(0, 0.0, 99, 0.0)
        self.assertFalse(result.reached)
        self.assertEqual(result.reason, "unknown_platform")

    def test_missing_localization(self) -> None:
        self.assertEqual(self.planner.plan(None, 0.0, 1, 0.0).reason, "no_localization")


class NavigatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.map_data = build_map()
        self.physics = PhysicsProfile()
        self.graph = PlatformGraph(self.map_data, self.physics)
        self.actions = FakeActions()
        self.navigator = PlatformNavigator(
            self.actions,
            self.physics,
            self.graph,
            PathPlanner(self.graph, self.physics),
            NavigatorConfig(),
        )

    def test_goal_sets_plan_and_ticks_without_blocking(self) -> None:
        self.navigator.set_goal(2, 500.0)
        began = time.monotonic()
        cmd = self.navigator.tick(NavObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0))
        self.assertLess(time.monotonic() - began, 0.3)
        self.assertNotEqual(cmd.state, NavState.IDLE.value)

    def test_reached_goal_returns_arrived(self) -> None:
        self.navigator.set_goal(0, 200.0)
        obs = NavObservation(now=1.0, wx=200.0, wy=400.0, platform_id=0)
        self.navigator.tick(obs)
        cmd = self.navigator.tick(NavObservation(now=1.1, wx=201.0, wy=400.0, platform_id=0))
        self.assertTrue(cmd.arrived or cmd.state == NavState.ARRIVED.value)

    def test_narrow_to_narrow_uses_micro_taps(self) -> None:
        narrow_map = MapData(
            map_id="n",
            platforms=(Platform(id=0, x1=0, y1=400, x2=20, y2=400), Platform(id=1, x1=30, y1=400, x2=50, y2=400)),
        )
        graph = PlatformGraph(narrow_map, self.physics, enable_teleport=False, enable_portals=False)
        nav = PlatformNavigator(self.actions, self.physics, graph, PathPlanner(graph, self.physics), NavigatorConfig())
        nav.set_goal(1, 40.0)
        for tick in range(12):
            nav.tick(NavObservation(now=1.0 + tick * 0.05, wx=9.5, wy=400.0, platform_id=0))
            if self.actions.keys_tapped:
                break
        self.assertIn("right", self.actions.keys_tapped)

    def test_jump_commit_releases_direction(self) -> None:
        self.navigator.set_goal(1, 600.0)
        edge = self.graph.edge_between(0, 1)
        self.assertIsNotNone(edge)
        assert edge is not None
        cmd = self.navigator.tick(NavObservation(now=1.0, wx=edge.takeoff_x, wy=400.0, platform_id=0))
        for _ in range(6):
            if ("combo", (("down", "right"), ("down", "jump"), ("up", "jump"))) in self.actions.events:
                break
            cmd = self.navigator.tick(NavObservation(now=1.1, wx=edge.takeoff_x, wy=400.0, platform_id=0))
        self.assertEqual(self.actions.direction, 0)
        self.assertTrue(any(event[0] == "combo" for event in self.actions.events))

    def test_landing_miss_triggers_replan(self) -> None:
        self.navigator.set_goal(1, 600.0)
        edge = self.graph.edge_between(0, 1)
        assert edge is not None
        self.navigator.tick(NavObservation(now=1.0, wx=edge.takeoff_x, wy=400.0, platform_id=0))
        # Force the FSM into the airborne state, then report a wrong platform.
        self.navigator.state = NavState.EXEC_JUMP
        self.navigator._edge = edge
        self.navigator._deadline = 1.0
        self.navigator.tick(NavObservation(now=2.0, wx=500.0, wy=400.0, platform_id=2))
        cmd = self.navigator.tick(NavObservation(now=2.1, wx=500.0, wy=400.0, platform_id=2))
        self.assertEqual(cmd.reason, "landing_missed")
        self.assertEqual(self.navigator.state, NavState.PLAN)

    def test_reset_transient_on_resume(self) -> None:
        self.navigator.set_goal(1, 600.0)
        self.navigator.tick(NavObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0))
        self.navigator.reset_transient_on_resume(2.0)
        self.assertEqual(self.navigator.state, NavState.PLAN)
        self.assertEqual(self.navigator.path, [])

    def test_paused_override_stops_motion(self) -> None:
        self.navigator.set_goal(1, 600.0)
        self.actions.override_active = True
        cmd = self.navigator.tick(NavObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0))
        self.assertEqual(cmd.reason, "paused")
        self.assertEqual(self.actions.direction, 0)


class MapLoaderIntegrationTest(unittest.TestCase):
    def test_demo_maps_load(self) -> None:
        loader = MapLoader("data/maps")
        ids = loader.available_maps()
        self.assertIn("101010000", ids)
        data = loader.load("101010000")
        self.assertIsNotNone(data)
        assert data is not None
        self.assertGreater(len(data.platforms), 0)
        self.assertGreater(len(data.ropes), 0)
        self.assertGreater(len(data.mob_platforms()), 0)
        self.assertTrue(data.minimap.has_canvas)


if __name__ == "__main__":
    unittest.main()
