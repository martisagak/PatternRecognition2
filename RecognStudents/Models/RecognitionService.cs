using System;
using System.Diagnostics;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms.Models
{
    internal static class RecognitionService
    {
        internal sealed class Result
        {
            public double[] Features { get; }
            public double[] Scores { get; }
            public int ClassIndex { get; }
            public string Symbol => DatasetStore.Symbol(ClassIndex);
            public string ClassName => DatasetStore.ClassName(ClassIndex);
            public TimeSpan PredictionDuration { get; }

            internal Result(double[] features, double[] scores, int classIndex, TimeSpan predictionDuration)
            {
                Features = features;
                Scores = scores;
                ClassIndex = classIndex;
                PredictionDuration = predictionDuration;
            }
        }

        public static Result Recognize(PreprocessResult sample, TrainedModel model)
        {
            if (model == null)
                throw new ArgumentNullException(nameof(model));

            var features = CharacterFeatureExtractor.Extract(sample, model.Configuration);
            if (features.Length != model.InputSize || Array.Exists(features, IsNonfinite))
                throw new InvalidOperationException("The feature vector is incompatible with the loaded model.");

            var stopwatch = Stopwatch.StartNew();
            var scores = model.Predict(features, out int classIndex);
            var duration = stopwatch.Elapsed;
            if (classIndex < 0 || classIndex >= StudentNetwork.ClassCount ||
                scores.Length != StudentNetwork.ClassCount || Array.Exists(scores, IsNonfinite))
                throw new InvalidOperationException("The model returned invalid activation scores.");
            return new Result(features, scores, classIndex, duration);
        }

        private static bool IsNonfinite(double value) => double.IsNaN(value) || double.IsInfinity(value);
    }
}
