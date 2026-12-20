using UnityEngine;

namespace CoopCity
{
    /// <summary>Minimal IMGUI overlay for watching the simulation in Play mode.</summary>
    public class CoopCityHUD : MonoBehaviour
    {
        private CityEnvController _controller;
        private GUIStyle _titleStyle;
        private GUIStyle _textStyle;

        private void Start()
        {
            _controller = FindObjectOfType<CityEnvController>();
        }

        private void EnsureStyles()
        {
            if (_titleStyle != null) return;
            _titleStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 16,
                fontStyle = FontStyle.Bold,
                normal = { textColor = Color.white },
            };
            _textStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 12,
                normal = { textColor = new Color(0.9f, 0.93f, 1f) },
            };
        }

        private void OnGUI()
        {
            if (_controller == null || _controller.Grid == null) return;
            EnsureStyles();

            const float width = 330f;
            const float height = 165f;
            Rect panel = new Rect(12f, 12f, width, height);
            GUI.color = new Color(0.05f, 0.07f, 0.11f, 0.86f);
            GUI.DrawTexture(panel, Texture2D.whiteTexture);
            GUI.color = Color.white;

            GUILayout.BeginArea(new Rect(panel.x + 12f, panel.y + 10f, panel.width - 24f, panel.height - 20f));
            GUILayout.Label("CoopCity - Cooperative City Logistics", _titleStyle);
            GUILayout.Label(
                $"Episode {_controller.EpisodeCount}   Step {_controller.StepCount}/{_controller.config.maxSteps}",
                _textStyle
            );
            GUILayout.Label(
                $"Demand remaining {_controller.RemainingDemand}/{_controller.InitialDemand}   Team reward {_controller.EpisodeTeamReward:F1}",
                _textStyle
            );
            GUILayout.Label(
                "Factories = orange pads | Shops = blue pads with demand\n" +
                "Trucks = capsules (cargo cube on top)\n" +
                "Manual play: Heuristic policy moves each truck automatically.",
                _textStyle
            );
            GUILayout.EndArea();
        }
    }
}
