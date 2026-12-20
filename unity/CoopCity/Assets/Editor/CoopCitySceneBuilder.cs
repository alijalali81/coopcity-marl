using System.IO;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace CoopCity.EditorTools
{
    /// <summary>
    /// Procedurally builds and saves the CoopCity demo scene from primitives.
    /// No binary scene or prefab assets are checked in: open the project, run
    /// CoopCity > Build Demo Scene, then press Play or run mlagents-learn.
    /// </summary>
    public static class CoopCitySceneBuilder
    {
        private const string ScenePath = "Assets/Scenes/CoopCity.unity";
        private const string MaterialDir = "Assets/Materials";

        [MenuItem("CoopCity/Build Demo Scene")]
        public static void BuildDemoScene()
        {
            EnsureFolders();
            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            var cfg = new CityConfig();
            var grid = new CityGrid(cfg);
            float cell = cfg.cellSize;
            float centerX = (grid.Cols - 1) * cell * 0.5f;
            float centerZ = (grid.Rows - 1) * cell * 0.5f;
            var center = new Vector3(centerX, 0f, centerZ);

            Material roadMat = GetMaterial("Road", new Color(0.16f, 0.18f, 0.22f), 0.05f);
            Material groundMat = GetMaterial("Ground", new Color(0.09f, 0.10f, 0.13f), 0.02f);
            Material factoryMat = GetMaterial("FactoryPad", new Color(0.95f, 0.55f, 0.12f), 0.25f);
            Material chimneyMat = GetMaterial("FactoryChimney", new Color(0.45f, 0.24f, 0.10f), 0.1f);
            Material shopMat = GetMaterial("ShopPad", new Color(0.15f, 0.55f, 0.95f), 0.25f);
            Material shopSignMat = GetMaterial("ShopSign", new Color(0.45f, 0.90f, 1.0f), 0.4f);
            Material truckMat = GetMaterial("Truck", new Color(0.95f, 0.95f, 0.98f), 0.3f);
            Material cargoMat = GetMaterial("Cargo", new Color(1.0f, 0.85f, 0.20f), 0.3f);
            Material[] buildingMats =
            {
                GetMaterial("BuildingA", new Color(0.28f, 0.32f, 0.42f), 0.1f),
                GetMaterial("BuildingB", new Color(0.34f, 0.30f, 0.38f), 0.1f),
                GetMaterial("BuildingC", new Color(0.24f, 0.34f, 0.36f), 0.1f),
                GetMaterial("BuildingD", new Color(0.38f, 0.34f, 0.30f), 0.1f),
            };

            // Ground.
            var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.name = "Ground";
            RemoveCollider(ground);
            ground.transform.position = new Vector3(centerX, -0.08f, centerZ);
            ground.transform.localScale = new Vector3(grid.Cols * cell / 10f, 1f, grid.Rows * cell / 10f);
            ground.GetComponent<Renderer>().sharedMaterial = groundMat;

            var cityRoot = new GameObject("City");
            for (int r = 0; r < grid.Rows; r++)
            {
                for (int c = 0; c < grid.Cols; c++)
                {
                    var cellPos = new Vector2Int(r, c);
                    if (grid.IsWalkable(cellPos))
                    {
                        var tile = CreateCube(
                            $"Road_{r}_{c}",
                            cityRoot.transform,
                            grid.CellToWorld(cellPos, -0.025f),
                            new Vector3(cell * 0.96f, 0.05f, cell * 0.96f),
                            roadMat
                        );
                        tile.GetComponent<Renderer>().sharedMaterial = roadMat;
                    }
                    else
                    {
                        float height = 0.7f + ((r * 31 + c * 17) % 10) * 0.18f;
                        Material mat = buildingMats[(r * 7 + c * 13) % buildingMats.Length];
                        CreateCube(
                            $"Building_{r}_{c}",
                            cityRoot.transform,
                            grid.CellToWorld(cellPos, height * 0.5f),
                            new Vector3(cell * 0.90f, height, cell * 0.90f),
                            mat
                        );
                    }
                }
            }

            // Factory pads + chimneys.
            for (int i = 0; i < grid.Factories.Count; i++)
            {
                Vector2Int f = grid.Factories[i];
                CreateCube(
                    $"FactoryPad_{i}",
                    cityRoot.transform,
                    grid.CellToWorld(f, 0.03f),
                    new Vector3(cell * 0.82f, 0.06f, cell * 0.82f),
                    factoryMat
                );
                var chimney = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                chimney.name = $"FactoryChimney_{i}";
                chimney.transform.SetParent(cityRoot.transform, true);
                RemoveCollider(chimney);
                chimney.transform.position = grid.CellToWorld(f, 0.60f) + new Vector3(0.28f * cell, 0f, 0.28f * cell);
                chimney.transform.localScale = new Vector3(cell * 0.18f, cell * 0.55f, cell * 0.18f);
                chimney.GetComponent<Renderer>().sharedMaterial = chimneyMat;
            }

            // Shop pads + floating sign cubes.
            for (int i = 0; i < grid.Shops.Count; i++)
            {
                Vector2Int s = grid.Shops[i];
                CreateCube(
                    $"ShopPad_{i}",
                    cityRoot.transform,
                    grid.CellToWorld(s, 0.03f),
                    new Vector3(cell * 0.82f, 0.06f, cell * 0.82f),
                    shopMat
                );
                CreateCube(
                    $"ShopSign_{i}",
                    cityRoot.transform,
                    grid.CellToWorld(s, 1.15f),
                    new Vector3(cell * 0.34f, cell * 0.12f, cell * 0.34f),
                    shopSignMat
                );
            }

            // Environment controller + HUD.
            var envGo = new GameObject("CityEnv");
            var controller = envGo.AddComponent<CityEnvController>();
            controller.config = cfg;

            var hudGo = new GameObject("HUD");
            hudGo.AddComponent<CoopCityHUD>();

            // Trucks.
            var agentsRoot = new GameObject("Agents");
            int numAgents = Mathf.Min(cfg.numAgents, grid.Starts.Count);
            for (int i = 0; i < numAgents; i++)
            {
                var agentGo = new GameObject($"Truck_{i}");
                agentGo.transform.SetParent(agentsRoot.transform, true);
                agentGo.transform.position = grid.CellToWorld(grid.Starts[i]);

                var body = GameObject.CreatePrimitive(PrimitiveType.Capsule);
                body.name = "Body";
                body.transform.SetParent(agentGo.transform, false);
                RemoveCollider(body);
                body.transform.localPosition = new Vector3(0f, 0.42f, 0f);
                body.transform.localScale = new Vector3(0.55f, 0.35f, 0.55f);
                body.GetComponent<Renderer>().sharedMaterial = truckMat;

                var cargo = GameObject.CreatePrimitive(PrimitiveType.Cube);
                cargo.name = "Cargo";
                cargo.transform.SetParent(agentGo.transform, false);
                RemoveCollider(cargo);
                cargo.transform.localPosition = new Vector3(0f, 0.92f, 0f);
                cargo.transform.localScale = new Vector3(0.35f, 0.35f, 0.35f);
                cargo.GetComponent<Renderer>().sharedMaterial = cargoMat;
                cargo.SetActive(false);

                var agent = agentGo.AddComponent<DeliveryAgent>();
                agent.controller = controller;
                agent.cargoVisual = cargo.transform;

                var behavior = agentGo.AddComponent<BehaviorParameters>();
                behavior.BehaviorName = "CoopCityTruck";
                behavior.BehaviorType = BehaviorType.Default;
                behavior.BrainParameters.VectorObservationSize = cfg.ObservationSize;
                behavior.BrainParameters.NumStackedVectorObservations = 1;
                behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(6);

                var requester = agentGo.AddComponent<DecisionRequester>();
                requester.DecisionPeriod = cfg.decisionPeriod;
                requester.TakeActionsBetweenDecisions = false;
            }

            // Camera.
            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            cam.orthographic = true;
            cam.orthographicSize = 7.3f;
            cam.nearClipPlane = 0.1f;
            cam.farClipPlane = 100f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.06f, 0.08f, 0.12f);
            camGo.transform.position = new Vector3(centerX, 16f, centerZ - 6.5f);
            camGo.transform.LookAt(center);
            camGo.AddComponent<AudioListener>();

            // Light.
            var lightGo = new GameObject("Directional Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.15f;
            light.shadows = LightShadows.Soft;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            Directory.CreateDirectory("Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log($"CoopCity demo scene created at {ScenePath}. Press Play or run mlagents-learn.");
        }

        [MenuItem("CoopCity/Build Standalone Player")]
        public static void BuildStandalonePlayer()
        {
            if (!File.Exists(ScenePath))
            {
                BuildDemoScene();
            }
            Directory.CreateDirectory("Builds");
            string extension = EditorUserBuildSettings.activeBuildTarget == BuildTarget.StandaloneOSX
                ? ".app"
                : string.Empty;
            string output = $"Builds/CoopCity{extension}";
            var report = BuildPipeline.BuildPlayer(
                new[] { ScenePath },
                output,
                EditorUserBuildSettings.activeBuildTarget,
                BuildOptions.None
            );
            Debug.Log($"CoopCity build finished: {report.summary.result} -> {output}");
        }

        private static void EnsureFolders()
        {
            if (!AssetDatabase.IsValidFolder("Assets/Scenes"))
            {
                AssetDatabase.CreateFolder("Assets", "Scenes");
            }
            if (!AssetDatabase.IsValidFolder(MaterialDir))
            {
                AssetDatabase.CreateFolder("Assets", "Materials");
            }
        }

        private static Material GetMaterial(string name, Color color, float smoothness)
        {
            string path = $"{MaterialDir}/{name}.mat";
            Material mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat != null) return mat;
            Shader shader = Shader.Find("Standard");
            if (shader == null) shader = Shader.Find("Diffuse");
            mat = new Material(shader);
            mat.color = color;
            if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness", smoothness);
            AssetDatabase.CreateAsset(mat, path);
            return mat;
        }

        private static GameObject CreateCube(
            string name, Transform parent, Vector3 position, Vector3 scale, Material material
        )
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = name;
            go.transform.SetParent(parent, true);
            RemoveCollider(go);
            go.transform.position = position;
            go.transform.localScale = scale;
            go.GetComponent<Renderer>().sharedMaterial = material;
            return go;
        }

        private static void RemoveCollider(GameObject go)
        {
            Collider collider = go.GetComponent<Collider>();
            if (collider != null)
            {
                Object.DestroyImmediate(collider);
            }
        }
    }
}
