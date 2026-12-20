using UnityEngine;

namespace CoopCity
{
    /// <summary>
    /// Hyperparameters and layout for the CoopCity Unity environment.
    /// Defaults mirror <c>coopcity/env.py</c> in the Python digital twin.
    /// Coordinates are (row, col) in grid space; x = row, y = col.
    /// </summary>
    [System.Serializable]
    public class CityConfig
    {
        [Header("Episode")]
        public int numAgents = 3;
        public int capacity = 2;
        public int maxSteps = 120;
        public int shopDemandMin = 1;
        public int shopDemandMax = 3;
        public int seed = 0;

        [Header("Rewards")]
        public float deliveryReward = 1.0f;
        public float pickupReward = 0.1f;
        public float stepPenalty = 0.005f;
        public float invalidPenalty = 0.02f;
        public float shapingCoef = 0.03f;
        public float completionBonus = 2.0f;

        [Header("City layout (row, col)")]
        [TextArea(6, 14)]
        public string map =
            "############\n" +
            "#..........#\n" +
            "#.##.##.##.#\n" +
            "#.##.##.##.#\n" +
            "#..........#\n" +
            "#.##.##.##.#\n" +
            "#.##.##.##.#\n" +
            "#..........#\n" +
            "#.##.##.##.#\n" +
            "#.##.##.##.#\n" +
            "#..........#\n" +
            "############";

        public Vector2Int[] factories =
        {
            new Vector2Int(1, 4),
            new Vector2Int(1, 7),
            new Vector2Int(4, 1),
        };

        public Vector2Int[] shops =
        {
            new Vector2Int(10, 4),
            new Vector2Int(10, 7),
            new Vector2Int(7, 10),
            new Vector2Int(4, 10),
        };

        public Vector2Int[] starts =
        {
            new Vector2Int(1, 1),
            new Vector2Int(1, 10),
            new Vector2Int(10, 1),
        };

        [Header("Visuals / training")]
        public float cellSize = 1.0f;
        public float moveDuration = 0.12f;
        public int decisionPeriod = 1;

        /// <summary>
        /// Number of floats in each agent's vector observation:
        /// own row/col/cargo (3) + four context flags (4) + target offset (2)
        /// + factory offsets + shop offsets/demand + teammate offsets/cargo
        /// + step fraction + remaining-demand fraction.
        /// Default: 9 + 6 + 12 + 6 + 2 = 35.
        /// </summary>
        public int ObservationSize =>
            9 + 2 * factories.Length + 3 * shops.Length + 3 * (numAgents - 1) + 2;
    }
}
