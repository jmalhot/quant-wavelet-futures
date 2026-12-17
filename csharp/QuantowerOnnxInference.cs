// =============================================================================
// QuantowerOnnxInference.cs
// Production C#/.NET Reference Wrapper for Quantower Futures Strategy Execution
//
// Consumes the ONNX artifact exported by `quant_wavelet.export.onnx_export`:
//   - Model:    artifacts/futures_wavelet_lgbm.onnx (zipmap=False flat float32)
//   - Contract: artifacts/model_contract.json
//   - Parity:   artifacts/golden_vectors.json (verify <= 1e-5 abs diff on startup)
//
// NuGet Dependencies:
//   - Microsoft.ML.OnnxRuntime (>= 1.18.0)
//   - System.Text.Json
// =============================================================================

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace QuantWavelet.Quantower
{
    public sealed class ConfluenceDecision
    {
        public float ProbShort { get; init; }
        public float ProbLong { get; init; }
        public double ConfluenceScore { get; init; }
        public int TargetPosition { get; init; } // -1 = Short, 0 = Flat, +1 = Long
        public bool EntropyGateBlocked { get; init; }
    }

    /// <summary>
    /// Thread-safe, low-latency ONNX Runtime wrapper designed to be invoked from
    /// Quantower's <c>OnNewQuote</c> / <c>OnBarClose</c> callback loop.
    /// </summary>
    public sealed class QuantowerWaveletModel : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly string _inputName;
        private readonly string _probOutputName;
        private readonly int _expectedFeatureCount;

        // Confluence weights loaded from model_contract.json
        private readonly double _wMl;
        private readonly double _wWavelet;
        private readonly double _wTech;
        private readonly double _wSr;
        private readonly double _metaProbLongGate;
        private readonly double _metaProbShortGate;
        private readonly double _longEntryThreshold;
        private readonly double _shortEntryThreshold;
        private readonly double _maxEntropyGate;

        public IReadOnlyList<string> FeatureOrder { get; }

        public QuantowerWaveletModel(string onnxModelPath, string contractJsonPath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(contractJsonPath));
            var root = doc.RootElement;

            _inputName = root.GetProperty("input_tensor").GetProperty("name").GetString()
                         ?? "features";
            _probOutputName = root.GetProperty("output_tensors")
                                  .GetProperty("probabilities_tensor_name").GetString()
                              ?? "probabilities";

            FeatureOrder = root.GetProperty("feature_order")
                               .EnumerateArray()
                               .Select(e => e.GetString()!)
                               .ToList();
            _expectedFeatureCount = FeatureOrder.Count;

            var cw = root.GetProperty("confluence_weights");
            _wMl = cw.GetProperty("weight_ml").GetDouble();
            _wWavelet = cw.GetProperty("weight_wavelet").GetDouble();
            _wTech = cw.GetProperty("weight_technical").GetDouble();
            _wSr = cw.GetProperty("weight_sr").GetDouble();
            _metaProbLongGate = cw.GetProperty("meta_prob_long_gate").GetDouble();
            _metaProbShortGate = cw.GetProperty("meta_prob_short_gate").GetDouble();
            _longEntryThreshold = cw.GetProperty("long_entry_threshold").GetDouble();
            _shortEntryThreshold = cw.GetProperty("short_entry_threshold").GetDouble();
            _maxEntropyGate = cw.GetProperty("max_entropy_gate").GetDouble();

            var opts = new SessionOptions
            {
                IntraOpNumThreads = 1,
                InterOpNumThreads = 1,
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            };
            _session = new InferenceSession(onnxModelPath, opts);
        }

        /// <summary>
        /// Runs single-bar inference (~15-60 microseconds on CPU) and returns (ProbShort, ProbLong).
        /// Caller must provide features in the exact order defined by <see cref="FeatureOrder"/>.
        /// </summary>
        public (float ProbShort, float ProbLong) PredictProbabilities(ReadOnlySpan<float> featureVector)
        {
            if (featureVector.Length != _expectedFeatureCount)
            {
                throw new ArgumentException(
                    $"Expected {_expectedFeatureCount} features matching model_contract.json, got {featureVector.Length}.");
            }

            // Clip identically to Python training contract [-15, +15]
            var clipped = new float[_expectedFeatureCount];
            for (int i = 0; i < _expectedFeatureCount; i++)
            {
                float v = featureVector[i];
                if (float.IsNaN(v) || float.IsInfinity(v))
                {
                    throw new InvalidOperationException(
                        $"Non-finite feature '{FeatureOrder[i]}' at index {i}; aborting live order signal.");
                }
                clipped[i] = Math.Clamp(v, -15.0f, 15.0f);
            }

            var inputTensor = new DenseTensor<float>(clipped, new[] { 1, _expectedFeatureCount });
            var inputs = new List<NamedOnnxValue>(1)
            {
                NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
            };

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
            var probTensor = results.First(r => r.Name == _probOutputName).AsTensor<float>();
            return (probTensor[0, 0], probTensor[0, 1]);
        }

        /// <summary>
        /// Evaluates the full Confluence Framework (ML + Wavelet + Technical + S/R + Entropy Gate)
        /// matching <c>quant_wavelet.modeling.confluence.compute_confluence_signals</c>.
        /// </summary>
        public ConfluenceDecision EvaluateBar(
            ReadOnlySpan<float> featureVector,
            double wavResidualZ,
            double wavLowToHighEnergy,
            double wavShannonEntropy,
            double rsi14Centered,
            double ret3VolNorm,
            double donchianPos20,
            double distToVwap20Atr)
        {
            var (pReject, pApprove) = PredictProbabilities(featureVector);

            // Primary wavelet pullback side: +1 when price dips below causal SWT fair value, -1 above
            double primarySide = wavResidualZ < 0.0 ? 1.0 : (wavResidualZ > 0.0 ? -1.0 : 0.0);
            double sMl = primarySide * Math.Clamp(2.0 * pApprove - 1.0, 0.0, 1.0);
            double sWav = Math.Tanh(-0.60 * wavResidualZ + 0.30 * wavLowToHighEnergy);
            double sTech = Math.Tanh(-0.75 * rsi14Centered - 0.25 * ret3VolNorm);
            double sSr = Math.Tanh(1.00 * (0.50 - donchianPos20) - 0.20 * distToVwap20Atr);

            bool blocked = wavShannonEntropy > _maxEntropyGate;
            double score = blocked
                ? 0.0
                : (_wMl * sMl + _wWavelet * sWav + _wTech * sTech + _wSr * sSr);

            int targetPos = (pApprove >= _metaProbLongGate && score >= _longEntryThreshold)
                ? 1
                : ((pApprove >= _metaProbShortGate && score <= _shortEntryThreshold) ? -1 : 0);

            return new ConfluenceDecision
            {
                ProbShort = pReject,
                ProbLong = pApprove,
                ConfluenceScore = score,
                TargetPosition = targetPos,
                EntropyGateBlocked = blocked
            };
        }

        /// <summary>
        /// Startup self-test: verifies C# OnnxRuntime outputs match Python golden vectors
        /// within the strict contract tolerance (<= 1e-5). Call in Strategy.OnRun().
        /// </summary>
        public void VerifyGoldenVectorsOrThrow(string goldenVectorsJsonPath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(goldenVectorsJsonPath));
            var root = doc.RootElement;
            double tol = root.GetProperty("tolerance_max_abs_diff").GetDouble();

            foreach (var vec in root.GetProperty("vectors").EnumerateArray())
            {
                float[] x = vec.GetProperty("features_float32")
                               .EnumerateArray()
                               .Select(v => v.GetSingle())
                               .ToArray();
                double expLong = vec.GetProperty("expected_prob_long").GetDouble();
                var (_, gotLong) = PredictProbabilities(x);

                double err = Math.Abs(expLong - gotLong);
                if (err > tol)
                {
                    throw new InvalidOperationException(
                        $"ONNX parity check FAILED for timestamp {vec.GetProperty("timestamp")}: " +
                        $"expected {expLong:F6}, got {gotLong:F6} (diff={err:E2} > tol={tol:E2}).");
                }
            }
        }

        public void Dispose() => _session.Dispose();
    }
}
