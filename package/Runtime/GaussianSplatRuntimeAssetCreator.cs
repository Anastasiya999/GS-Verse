// SPDX-License-Identifier: MIT

using GaussianSplatting.Runtime.Utils;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace GaussianSplatting.Runtime
{
    [BurstCompile]
    public class GaussianSplatRuntimeAssetCreator
    {
        const string kCamerasJson = "cameras.json";

        DataQuality m_Quality = DataQuality.Medium;
        GaussianSplatAsset.VectorFormat m_FormatPos;
        GaussianSplatAsset.VectorFormat m_FormatScale;
        GaussianSplatAsset.ColorFormat m_FormatColor;
        GaussianSplatAsset.SHFormat m_FormatSH;

        bool isUsingChunks =>
            m_FormatPos != GaussianSplatAsset.VectorFormat.Float32 ||
            m_FormatScale != GaussianSplatAsset.VectorFormat.Float32 ||
            m_FormatColor != GaussianSplatAsset.ColorFormat.Float32x4 ||
            m_FormatSH != GaussianSplatAsset.SHFormat.Float32;

        public void SetQualityLevel(DataQuality quality)
        {
            m_Quality = quality;

            if (m_Quality == DataQuality.Custom) return;
            var res = Quality.GetFormatFromQualityLevel(m_Quality);

            m_FormatPos = res.FormatPos;
            m_FormatScale = res.FormatScale;
            m_FormatColor = res.FormatColor;
            m_FormatSH = res.FormatSH;
        }

        // public unsafe GaussianSplatRuntimeAsset CreateAsset(string name, string inputFile, bool importCameras = false)
        // {
        //     GaussianSplatAsset.CameraInfo[] cameras = GaussianSplatAssetCreateTask.LoadJsonCamerasFile(inputFile, kCamerasJson, importCameras);
        //     NativeArray<InputSplatData> inputSplats = GaussianSplatAssetCreateTask.LoadInputSplatFile(inputFile);

        //     return CreateAsset(name, inputSplats, cameras);
        // }

        public unsafe NativeArray<InputSplatData> CreateAsset(string inputFile)
        {
            NativeArray<InputSplatData> inputSplats = GaussianSplatAssetCreateTask.LoadInputSplatFile(inputFile);

            return inputSplats;
        }

        /// <param name="reorderMorton">
        /// Morton reordering improves memory locality for static splats, but it shuffles splat indices.
        /// Pass false for deformable (GaMeS) objects so GPU splat i == input splat i, which enables
        /// GaussianSplatRenderer's in-place deformation update (no asset rebuild per deformation).
        /// </param>
        public unsafe GaussianSplatRuntimeAsset CreateAsset(string name, NativeArray<InputSplatData> inputSplats, TextAsset alphaData, TextAsset scaleData, string pointCloudPath, GaussianSplatAsset.CameraInfo[] cameras = null, bool reorderMorton = true)
        {
            if (inputSplats.Length == 0)
            {
                Debug.LogError("No splats found in input file.");
                return null;
            }

            float3 boundsMin, boundsMax;
            var boundsJob = new GaussianSplatAssetCreateTask.CalcBoundsJob
            {
                m_BoundsMin = &boundsMin,
                m_BoundsMax = &boundsMax,
                m_SplatData = inputSplats
            };
            boundsJob.Schedule().Complete();



            if (reorderMorton)
                GaussianSplatAssetCreateTask.ReorderMorton(inputSplats, boundsMin, boundsMax);

            GaussianSplatAssetCreateTask.LinearizeData(inputSplats);


            // cluster SHs
            NativeArray<int> splatSHIndices = default;
            NativeArray<GaussianSplatAsset.SHTableItemFloat16> clusteredSHs = default;
            if (m_FormatSH >= GaussianSplatAsset.SHFormat.Cluster64k)
            {
                GaussianSplatAssetCreateTask.ClusterSHs(inputSplats, m_FormatSH, out clusteredSHs, out splatSHIndices, null);
            }

            GaussianSplatRuntimeAsset asset = new GaussianSplatRuntimeAsset();
            asset.Initialize(name, inputSplats.Length, m_FormatPos, m_FormatScale, m_FormatColor, m_FormatSH, boundsMin, boundsMax, cameras, pointCloudPath);

            var dataHash = new Hash128((uint)asset.splatCount, (uint)asset.formatVersion, 0, 0);

            NativeArray<byte> chunkData = default;
            NativeArray<byte> posData = default;
            NativeArray<byte> otherData = default;
            NativeArray<byte> colorData = default;
            NativeArray<byte> shData = default;

            // if we are using full lossless (FP32) data, then do not use any chunking, and keep data as-is
            bool useChunks = isUsingChunks;
            if (useChunks)
                GaussianSplatAssetCreateTask.CreateChunkData(inputSplats, out chunkData, ref dataHash);
            GaussianSplatAssetCreateTask.CreatePositionsData(m_FormatPos, inputSplats, out posData, ref dataHash);
            GaussianSplatAssetCreateTask.CreateOtherData(m_FormatScale, inputSplats, out otherData, ref dataHash, splatSHIndices);
            GaussianSplatAssetCreateTask.CreateColorData(m_FormatColor, inputSplats, out colorData, ref dataHash);
            GaussianSplatAssetCreateTask.CreateSHData(m_FormatSH, inputSplats, out shData, ref dataHash, clusteredSHs);
            asset.SetDataHash(dataHash);

            splatSHIndices.Dispose();
            clusteredSHs.Dispose();

            asset.setAssetData(
               useChunks ? chunkData : default,
                posData,
                otherData,
               colorData,
               shData, alphaData, scaleData);

            return asset;
        }
    }
}