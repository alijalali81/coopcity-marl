using System;
using System.Collections.Generic;
using UnityEngine;

namespace CoopCity
{
    /// <summary>Parsed city map and grid helpers.</summary>
    public class CityGrid
    {
        public readonly CityConfig Config;
        public readonly int Rows;
        public readonly int Cols;
        public readonly IReadOnlyList<Vector2Int> Factories;
        public readonly IReadOnlyList<Vector2Int> Shops;
        public readonly IReadOnlyList<Vector2Int> Starts;

        private readonly bool[,] _walkable;

        public CityGrid(CityConfig config)
        {
            Config = config;
            string[] lines = config.map.Replace("\r", "").Split('\n');
            if (lines.Length == 0 || lines[0].Length == 0)
            {
                throw new ArgumentException("City map is empty");
            }

            Rows = lines.Length;
            Cols = lines[0].Length;
            _walkable = new bool[Rows, Cols];
            for (int r = 0; r < Rows; r++)
            {
                if (lines[r].Length != Cols)
                {
                    throw new ArgumentException("City map rows must have equal length");
                }
                for (int c = 0; c < Cols; c++)
                {
                    _walkable[r, c] = lines[r][c] != '#';
                }
            }

            Factories = config.factories;
            Shops = config.shops;
            Starts = config.starts;
            ValidateCells(Factories, "factory");
            ValidateCells(Shops, "shop");
            ValidateCells(Starts, "start");
            if (Starts.Count < config.numAgents)
            {
                throw new ArgumentException("Not enough start cells for numAgents");
            }
        }

        private void ValidateCells(IReadOnlyList<Vector2Int> cells, string label)
        {
            for (int i = 0; i < cells.Count; i++)
            {
                if (!IsWalkable(cells[i]))
                {
                    throw new ArgumentException($"{label} cell {cells[i]} is not walkable");
                }
            }
        }

        public bool IsWalkable(Vector2Int cell)
        {
            return cell.x >= 0 && cell.x < Rows
                && cell.y >= 0 && cell.y < Cols
                && _walkable[cell.x, cell.y];
        }

        public bool IsFactory(Vector2Int cell)
        {
            for (int i = 0; i < Factories.Count; i++)
            {
                if (Factories[i] == cell) return true;
            }
            return false;
        }

        public int ShopIndex(Vector2Int cell)
        {
            for (int i = 0; i < Shops.Count; i++)
            {
                if (Shops[i] == cell) return i;
            }
            return -1;
        }

        public Vector3 CellToWorld(Vector2Int cell)
        {
            return new Vector3(cell.y * Config.cellSize, 0f, cell.x * Config.cellSize);
        }

        public Vector3 CellToWorld(Vector2Int cell, float y)
        {
            return new Vector3(cell.y * Config.cellSize, y, cell.x * Config.cellSize);
        }

        public static int Manhattan(Vector2Int a, Vector2Int b)
        {
            return Mathf.Abs(a.x - b.x) + Mathf.Abs(a.y - b.y);
        }
    }
}
