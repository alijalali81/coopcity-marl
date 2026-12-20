using System.Collections.Generic;
using Unity.MLAgents;
using UnityEngine;

namespace CoopCity
{
    /// <summary>
    /// Owns the city state (shop demand, step counter, team reward) and the
    /// <see cref="SimpleMultiAgentGroup"/> used for shared rewards.
    /// </summary>
    public class CityEnvController : MonoBehaviour
    {
        public CityConfig config = new CityConfig();

        public CityGrid Grid { get; private set; }
        public SimpleMultiAgentGroup Group { get; private set; }
        public IReadOnlyList<DeliveryAgent> Agents => _agents;
        public int[] Demand { get; private set; }
        public int InitialDemand { get; private set; }
        public int StepCount { get; private set; }
        public int EpisodeCount { get; private set; }
        public float EpisodeTeamReward { get; private set; }

        private readonly List<DeliveryAgent> _agents = new List<DeliveryAgent>();
        private System.Random _rng;
        private int _actedThisStep;
        private bool _initialized;

        public int RemainingDemand
        {
            get
            {
                int total = 0;
                if (Demand == null) return 0;
                for (int i = 0; i < Demand.Length; i++) total += Demand[i];
                return total;
            }
        }

        private void Awake()
        {
            EnsureInitialized();
        }

        /// <summary>
        /// Builds the runtime state. Safe to call from any script before Awake
        /// runs, so agent initialization cannot race the controller's Awake.
        /// </summary>
        public void EnsureInitialized()
        {
            if (_initialized) return;
            _initialized = true;
            Grid = new CityGrid(config);
            Demand = new int[Grid.Shops.Count];
            Group = new SimpleMultiAgentGroup();
            _rng = new System.Random(config.seed * 1009 + 17);
            ResetCity();
        }

        private void OnDestroy()
        {
            Group?.Dispose();
        }

        /// <summary>Registers an agent with the shared group and returns its index.</summary>
        public int RegisterAgent(DeliveryAgent agent)
        {
            if (agent == null) return -1;
            EnsureInitialized();
            int existing = _agents.IndexOf(agent);
            if (existing >= 0) return existing;

            int index = _agents.Count;
            _agents.Add(agent);
            Group.RegisterAgent(agent);
            return index;
        }

        public void ResetCity()
        {
            EnsureInitialized();
            EpisodeCount++;
            InitialDemand = 0;
            for (int i = 0; i < Demand.Length; i++)
            {
                Demand[i] = _rng.Next(config.shopDemandMin, config.shopDemandMax + 1);
                InitialDemand += Demand[i];
            }
            StepCount = 0;
            _actedThisStep = 0;
            EpisodeTeamReward = 0f;
        }

        public void AddReward(float reward)
        {
            EpisodeTeamReward += reward;
            Group.AddGroupReward(reward);
        }

        /// <summary>
        /// Called by each agent at the end of its action. Once every agent has
        /// acted, advances the step and ends the shared episode if needed.
        /// </summary>
        public void NotifyAgentActed()
        {
            _actedThisStep++;
            if (_actedThisStep < _agents.Count) return;

            _actedThisStep = 0;
            StepCount++;
            bool allDelivered = RemainingDemand == 0;
            if (allDelivered || StepCount >= config.maxSteps)
            {
                if (allDelivered)
                {
                    AddReward(config.completionBonus);
                }
                ResetCity();
                Group.EndGroupEpisode();
            }
        }

        public bool IsOccupied(Vector2Int cell, DeliveryAgent except)
        {
            for (int i = 0; i < _agents.Count; i++)
            {
                DeliveryAgent other = _agents[i];
                if (other == null || ReferenceEquals(other, except)) continue;
                if (other.GridPosition == cell) return true;
            }
            return false;
        }
    }
}
