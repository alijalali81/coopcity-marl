using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace CoopCity
{
    /// <summary>
    /// A delivery truck. Observes local features, takes one of six discrete
    /// actions (stay, north, south, west, east, interact) and writes the same
    /// team reward as the Python digital twin.
    /// </summary>
    public class DeliveryAgent : Agent
    {
        public CityEnvController controller;
        public Transform cargoVisual;

        public int AgentIndex { get; private set; } = -1;
        public Vector2Int GridPosition { get; private set; }
        public int Cargo { get; private set; }

        private Vector3 _targetWorld;
        private bool _hasTarget;

        public override void Initialize()
        {
            MaxStep = 0; // episode length is controlled by CityEnvController
            if (controller == null)
            {
                controller = FindObjectOfType<CityEnvController>();
            }
            if (controller != null)
            {
                AgentIndex = controller.RegisterAgent(this);
            }
        }

        public override void OnEpisodeBegin()
        {
            if (controller == null)
            {
                controller = FindObjectOfType<CityEnvController>();
            }
            if (controller == null) return;
            controller.EnsureInitialized();
            if (AgentIndex < 0)
            {
                AgentIndex = controller.RegisterAgent(this);
            }
            if (AgentIndex < 0 || controller.Grid.Starts.Count == 0) return;
            GridPosition = controller.Grid.Starts[AgentIndex % controller.Grid.Starts.Count];
            Cargo = 0;
            SnapToGrid();
            UpdateCargoVisual();
        }

        // ------------------------------------------------------------ observations
        public override void CollectObservations(VectorSensor sensor)
        {
            if (controller == null || controller.Grid == null)
            {
                // 35 = 9 + 2*3 factories + 3*4 shops + 3*2 teammates + 2.
                for (int i = 0; i < 35; i++) sensor.AddObservation(0f);
                return;
            }

            CityGrid grid = controller.Grid;
            CityConfig cfg = controller.config;
            float denomRow = Mathf.Max(grid.Rows - 1, 1);
            float denomCol = Mathf.Max(grid.Cols - 1, 1);

            bool atFactory = grid.IsFactory(GridPosition);
            int shopIndex = grid.ShopIndex(GridPosition);
            bool atShop = shopIndex >= 0;
            bool canPickup = atFactory && Cargo < cfg.capacity;
            bool canDeliver = atShop && Cargo > 0 && controller.Demand[shopIndex] > 0;

            sensor.AddObservation(GridPosition.x / denomRow);
            sensor.AddObservation(GridPosition.y / denomCol);
            sensor.AddObservation(Cargo / (float)cfg.capacity);
            sensor.AddObservation(atFactory ? 1f : 0f);
            sensor.AddObservation(atShop ? 1f : 0f);
            sensor.AddObservation(canPickup ? 1f : 0f);
            sensor.AddObservation(canDeliver ? 1f : 0f);

            if (TryNearestTarget(out Vector2Int target))
            {
                sensor.AddObservation((target.x - GridPosition.x) / denomRow);
                sensor.AddObservation((target.y - GridPosition.y) / denomCol);
            }
            else
            {
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
            }

            for (int i = 0; i < grid.Factories.Count; i++)
            {
                Vector2Int f = grid.Factories[i];
                sensor.AddObservation((f.x - GridPosition.x) / denomRow);
                sensor.AddObservation((f.y - GridPosition.y) / denomCol);
            }

            for (int i = 0; i < grid.Shops.Count; i++)
            {
                Vector2Int s = grid.Shops[i];
                sensor.AddObservation((s.x - GridPosition.x) / denomRow);
                sensor.AddObservation((s.y - GridPosition.y) / denomCol);
                sensor.AddObservation(controller.Demand[i] / (float)Mathf.Max(cfg.shopDemandMax, 1));
            }

            IReadOnlyList<DeliveryAgent> agents = controller.Agents;
            for (int i = 0; i < agents.Count; i++)
            {
                DeliveryAgent other = agents[i];
                if (other == null || ReferenceEquals(other, this)) continue;
                sensor.AddObservation((other.GridPosition.x - GridPosition.x) / denomRow);
                sensor.AddObservation((other.GridPosition.y - GridPosition.y) / denomCol);
                sensor.AddObservation(other.Cargo / (float)cfg.capacity);
            }

            sensor.AddObservation(controller.StepCount / (float)cfg.maxSteps);
            sensor.AddObservation(
                controller.RemainingDemand / (float)Mathf.Max(controller.InitialDemand, 1)
            );
        }

        // ----------------------------------------------------------------- actions
        public override void OnActionReceived(ActionBuffers actions)
        {
            if (controller == null || controller.Grid == null || AgentIndex < 0) return;

            CityGrid grid = controller.Grid;
            CityConfig cfg = controller.config;
            int action = actions.DiscreteActions[0];

            // Shaping uses the target set that was relevant before the action.
            List<Vector2Int> targetSet = TargetCells(Cargo > 0);
            int oldDistance = MinDistanceTo(targetSet);

            float reward = -cfg.stepPenalty;
            bool invalid = false;

            switch (action)
            {
                case 1:
                    TryMove(new Vector2Int(-1, 0), ref reward, ref invalid);
                    break;
                case 2:
                    TryMove(new Vector2Int(1, 0), ref reward, ref invalid);
                    break;
                case 3:
                    TryMove(new Vector2Int(0, -1), ref reward, ref invalid);
                    break;
                case 4:
                    TryMove(new Vector2Int(0, 1), ref reward, ref invalid);
                    break;
                case 5:
                    Interact(ref reward, ref invalid);
                    break;
                case 0:
                    break;
                default:
                    invalid = true;
                    break;
            }

            if (invalid)
            {
                reward -= cfg.invalidPenalty;
            }

            if (cfg.shapingCoef != 0f && oldDistance >= 0)
            {
                int newDistance = MinDistanceTo(targetSet);
                if (newDistance >= 0)
                {
                    reward += cfg.shapingCoef * (oldDistance - newDistance);
                }
            }

            controller.AddReward(reward);
            controller.NotifyAgentActed();
        }

        private void TryMove(Vector2Int delta, ref float reward, ref bool invalid)
        {
            CityGrid grid = controller.Grid;
            Vector2Int target = GridPosition + delta;
            if (grid.IsWalkable(target) && !controller.IsOccupied(target, this))
            {
                GridPosition = target;
                _targetWorld = grid.CellToWorld(GridPosition);
                _hasTarget = true;
            }
            else
            {
                invalid = true;
            }
        }

        private void Interact(ref float reward, ref bool invalid)
        {
            CityConfig cfg = controller.config;
            if (controller.Grid.IsFactory(GridPosition))
            {
                if (Cargo < cfg.capacity)
                {
                    Cargo++;
                    reward += cfg.pickupReward;
                    UpdateCargoVisual();
                }
                else
                {
                    invalid = true;
                }
                return;
            }

            int shopIndex = controller.Grid.ShopIndex(GridPosition);
            if (shopIndex >= 0)
            {
                if (Cargo > 0 && controller.Demand[shopIndex] > 0)
                {
                    int amount = Mathf.Min(Cargo, controller.Demand[shopIndex]);
                    Cargo -= amount;
                    controller.Demand[shopIndex] -= amount;
                    reward += cfg.deliveryReward * amount;
                    UpdateCargoVisual();
                }
                else
                {
                    invalid = true;
                }
            }
            else
            {
                invalid = true;
            }
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            ActionSegment<int> discrete = actionsOut.DiscreteActions;
            discrete[0] = 0;
            if (controller == null || controller.Grid == null || AgentIndex < 0) return;
            if (!TryNearestTarget(out Vector2Int target)) return;
            if (GridPosition == target)
            {
                discrete[0] = 5;
                return;
            }

            int dr = target.x - GridPosition.x;
            int dc = target.y - GridPosition.y;
            int primary = 0;
            int secondary = 0;
            if (Mathf.Abs(dr) >= Mathf.Abs(dc))
            {
                if (dr != 0) primary = dr < 0 ? 1 : 2;
                if (dc != 0) secondary = dc < 0 ? 3 : 4;
            }
            else
            {
                if (dc != 0) primary = dc < 0 ? 3 : 4;
                if (dr != 0) secondary = dr < 0 ? 1 : 2;
            }

            if (CanMove(primary))
            {
                discrete[0] = primary;
            }
            else if (CanMove(secondary))
            {
                discrete[0] = secondary;
            }
        }

        private bool CanMove(int action)
        {
            if (action == 0) return false;
            Vector2Int delta = ActionDelta(action);
            Vector2Int target = GridPosition + delta;
            return controller.Grid.IsWalkable(target) && !controller.IsOccupied(target, this);
        }

        private static Vector2Int ActionDelta(int action)
        {
            switch (action)
            {
                case 1: return new Vector2Int(-1, 0);
                case 2: return new Vector2Int(1, 0);
                case 3: return new Vector2Int(0, -1);
                case 4: return new Vector2Int(0, 1);
                default: return Vector2Int.zero;
            }
        }

        // ---------------------------------------------------------------- helpers
        private List<Vector2Int> TargetCells(bool carrying)
        {
            var cells = new List<Vector2Int>();
            if (controller == null || controller.Grid == null) return cells;
            if (carrying)
            {
                IReadOnlyList<Vector2Int> shops = controller.Grid.Shops;
                for (int i = 0; i < shops.Count; i++)
                {
                    if (controller.Demand[i] > 0) cells.Add(shops[i]);
                }
            }
            else
            {
                IReadOnlyList<Vector2Int> factories = controller.Grid.Factories;
                for (int i = 0; i < factories.Count; i++) cells.Add(factories[i]);
            }
            return cells;
        }

        private bool TryNearestTarget(out Vector2Int target)
        {
            List<Vector2Int> cells = TargetCells(Cargo > 0);
            target = default;
            if (cells.Count == 0) return false;
            int bestDistance = int.MaxValue;
            for (int i = 0; i < cells.Count; i++)
            {
                int distance = CityGrid.Manhattan(GridPosition, cells[i]);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    target = cells[i];
                }
            }
            return true;
        }

        private int MinDistanceTo(List<Vector2Int> cells)
        {
            if (cells == null || cells.Count == 0) return -1;
            int best = int.MaxValue;
            for (int i = 0; i < cells.Count; i++)
            {
                int distance = CityGrid.Manhattan(GridPosition, cells[i]);
                if (distance < best) best = distance;
            }
            return best;
        }

        // ----------------------------------------------------------------- visuals
        private void SnapToGrid()
        {
            _targetWorld = controller.Grid.CellToWorld(GridPosition);
            _hasTarget = true;
            transform.position = _targetWorld;
        }

        private void UpdateCargoVisual()
        {
            if (cargoVisual == null) return;
            cargoVisual.gameObject.SetActive(Cargo > 0);
            float scale = 0.35f + 0.12f * Cargo;
            cargoVisual.localScale = new Vector3(scale, scale, scale);
        }

        private void Update()
        {
            if (!_hasTarget || controller == null || controller.Grid == null) return;
            float speed = controller.config.cellSize / Mathf.Max(controller.config.moveDuration, 0.01f);
            transform.position = Vector3.MoveTowards(transform.position, _targetWorld, speed * Time.deltaTime);
            if ((transform.position - _targetWorld).sqrMagnitude < 1e-6f)
            {
                transform.position = _targetWorld;
                _hasTarget = false;
            }
        }
    }
}
