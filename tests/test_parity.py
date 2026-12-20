"""Static parity checks between the Python twin and the Unity C# sources."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    DEFAULT_FACTORIES,
    DEFAULT_MAP,
    DEFAULT_SHOPS,
    DEFAULT_STARTS,
    CityConfig,
    CoopCityEnv,
)


def _csharp_config() -> str:
    return (ROOT / "unity/CoopCity/Assets/Scripts/CityConfig.cs").read_text(
        encoding="utf-8"
    )


def _parse_cells(source: str, field: str) -> tuple[tuple[int, int], ...]:
    match = re.search(
        rf"public Vector2Int\[\] {field}\s*=\s*\{{(.*?)\}};", source, re.S
    )
    assert match is not None, f"could not find {field} in CityConfig.cs"
    return tuple(
        (int(a), int(b))
        for a, b in re.findall(r"new Vector2Int\((\d+),\s*(\d+)\)", match.group(1))
    )


class TestUnityPythonParity(unittest.TestCase):
    def test_csharp_scalar_defaults_match_python(self) -> None:
        source = _csharp_config()
        csharp: dict[str, float] = {}
        for kind, name, value in re.findall(
            r"public (int|float) (\w+)\s*=\s*([-0-9.]+)f?;", source
        ):
            csharp[name] = int(float(value)) if kind == "int" else float(value)

        py = CityConfig()
        expected = {
            "numAgents": py.num_agents,
            "capacity": py.capacity,
            "maxSteps": py.max_steps,
            "shopDemandMin": py.shop_demand_min,
            "shopDemandMax": py.shop_demand_max,
            "seed": py.seed,
            "deliveryReward": py.delivery_reward,
            "pickupReward": py.pickup_reward,
            "stepPenalty": py.step_penalty,
            "invalidPenalty": py.invalid_penalty,
            "shapingCoef": py.shaping_coef,
            "completionBonus": py.completion_bonus,
        }
        for name, value in expected.items():
            self.assertIn(name, csharp)
            self.assertAlmostEqual(csharp[name], value, places=6, msg=name)

    def test_csharp_map_and_entities_match_python(self) -> None:
        source = _csharp_config()
        map_match = re.search(r"public string map\s*=(.*?);", source, re.S)
        self.assertIsNotNone(map_match)
        raw = "".join(re.findall(r'"([^"]*)"', map_match.group(1)))
        rows = tuple(line for line in raw.replace("\\n", "\n").split("\n") if line)
        self.assertEqual(rows, DEFAULT_MAP)
        self.assertEqual(_parse_cells(source, "factories"), DEFAULT_FACTORIES)
        self.assertEqual(_parse_cells(source, "shops"), DEFAULT_SHOPS)
        self.assertEqual(_parse_cells(source, "starts"), DEFAULT_STARTS)

    def test_observation_size_behavior_name_and_yaml(self) -> None:
        source = _csharp_config()
        self.assertIn(
            "9 + 2 * factories.Length + 3 * shops.Length + 3 * (numAgents - 1) + 2",
            source,
        )
        env = CoopCityEnv(CityConfig())
        computed = (
            9
            + 2 * len(DEFAULT_FACTORIES)
            + 3 * len(DEFAULT_SHOPS)
            + 3 * (CityConfig().num_agents - 1)
            + 2
        )
        self.assertEqual(computed, env.obs_dim)
        self.assertEqual(env.obs_dim, 35)

        builder = (
            ROOT / "unity/CoopCity/Assets/Editor/CoopCitySceneBuilder.cs"
        ).read_text(encoding="utf-8")
        name_match = re.search(r'BehaviorName\s*=\s*"([^"]+)"', builder)
        self.assertIsNotNone(name_match)
        behavior_name = name_match.group(1)

        yaml_text = (ROOT / "config/coopcity_ppo.yaml").read_text(encoding="utf-8")
        yaml_match = re.search(r"^behaviors:\s*\n\s+([A-Za-z0-9_]+):", yaml_text, re.M)
        self.assertIsNotNone(yaml_match)
        self.assertEqual(yaml_match.group(1), behavior_name)

        driver = (
            ROOT / "unity/CoopCity/Assets/Scripts/DeliveryAgent.cs"
        ).read_text(encoding="utf-8")
        self.assertIn("ActionSpec.MakeDiscrete(6)", builder)
        self.assertIn("controller.AddReward(reward)", driver)
        self.assertIn("SimpleMultiAgentGroup", (
            ROOT / "unity/CoopCity/Assets/Scripts/CityEnvController.cs"
        ).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
