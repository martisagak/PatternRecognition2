using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms.Models
{
    internal enum NetworkImplementation
    {
        Custom,
        AForge
    }

    internal sealed class TrainedModel
    {
        internal const int HiddenSize = 24;
        internal const double SigmoidSlope = 1.0;
        internal const double LearningRate = 0.3;
        internal const double Momentum = 0;
        private readonly StudentNetwork custom;
        private readonly AForgeMlpClassifier library;

        public NetworkImplementation Implementation { get; }
        public SensorConfiguration Configuration { get; }
        public int InputSize { get; }
        public int Seed { get; }
        public int CompletedEpochs { get; private set; }

        internal TrainedModel(NetworkImplementation implementation, SensorConfiguration configuration, int seed,
            int completedEpochs = 0, (double[] Weights, double[] Biases)? parameters = null)
        {
            Implementation = implementation;
            Configuration = configuration;
            InputSize = ModelTrainer.GetInputSize(configuration);
            Seed = seed;
            CompletedEpochs = completedEpochs;
            var structure = new[] { InputSize, HiddenSize, StudentNetwork.ClassCount };
            switch (implementation)
            {
                case NetworkImplementation.Custom:
                    custom = new StudentNetwork(structure, seed);
                    if (parameters.HasValue)
                        custom.ImportParameters(parameters.Value.Weights, parameters.Value.Biases);
                    break;
                case NetworkImplementation.AForge:
                    library = new AForgeMlpClassifier(InputSize);
                    var initial = parameters ?? new StudentNetwork(structure, seed).ExportParameters();
                    library.ImportParameters(initial.Weights, initial.Biases);
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(implementation));
            }
        }

        public double[] Predict(double[] input, out int classIndex) =>
            custom != null ? custom.Predict(input, out classIndex) : library.Predict(input, out classIndex);

        internal void TrainEpoch(IReadOnlyList<(double[] Input, int ClassIndex)> samples)
        {
            if (custom != null)
                custom.TrainOnDataSet(samples, 1, 0);
            else
                library.TrainOnDataSet(samples, 1);
            CompletedEpochs++;
        }

        internal (double[] Weights, double[] Biases) ExportParameters() =>
            custom != null ? custom.ExportParameters() : library.ExportParameters();
    }

    internal static class ModelTrainer
    {
        public const int DefaultEpochCount = 200;
        public const int DefaultSeed = 42;

        internal sealed class DatasetSplit
        {
            public IReadOnlyList<string> TrainingIds { get; }
            public IReadOnlyList<string> TestIds { get; }

            internal DatasetSplit(List<string> trainingIds, List<string> testIds)
            {
                TrainingIds = trainingIds.AsReadOnly();
                TestIds = testIds.AsReadOnly();
            }
        }

        internal sealed class EvaluationResult
        {
            public NetworkImplementation Implementation { get; }
            public SensorConfiguration Configuration { get; }
            public int TrainingCount { get; }
            public int Correct { get; }
            public int Incorrect => Total - Correct;
            public int Total { get; }
            public int TestCount => Total;
            public double Accuracy => Correct / (double)Total;
            public TimeSpan TrainingDuration { get; }
            public TimeSpan EvaluationDuration { get; }

            internal EvaluationResult(NetworkImplementation implementation, SensorConfiguration configuration,
                int trainingCount, int correct, int total, TimeSpan trainingDuration, TimeSpan evaluationDuration)
            {
                Implementation = implementation;
                Configuration = configuration;
                TrainingCount = trainingCount;
                Correct = correct;
                Total = total;
                TrainingDuration = trainingDuration;
                EvaluationDuration = evaluationDuration;
            }
        }

        public static DatasetSplit CreateSplit(IEnumerable<(string SampleId, int ClassIndex)> samples, int seed = DefaultSeed)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));

            var groups = Enumerable.Range(0, StudentNetwork.ClassCount).Select(_ => new List<string>()).ToArray();
            var ids = new HashSet<string>(StringComparer.Ordinal);
            foreach (var sample in samples)
            {
                if (string.IsNullOrEmpty(sample.SampleId) || !ids.Add(sample.SampleId))
                    throw new InvalidDataException("A split requires unique, nonempty sample IDs.");
                if (sample.ClassIndex < 0 || sample.ClassIndex >= groups.Length)
                    throw new InvalidDataException("Invalid class index for sample " + sample.SampleId + ".");
                groups[sample.ClassIndex].Add(sample.SampleId);
            }

            var insufficient = Enumerable.Range(0, groups.Length).Where(i => groups[i].Count < 2)
                .Select(i => DatasetStore.ClassName(i) + " (" + groups[i].Count + ")").ToArray();
            if (insufficient.Length != 0)
                throw new InvalidDataException("Held-out evaluation needs at least two originals per class. Add samples for: " +
                    string.Join(", ", insufficient) + ".");

            var training = new List<string>();
            var test = new List<string>();
            var random = new Random(seed);
            foreach (var group in groups)
            {
                group.Sort(StringComparer.Ordinal);
                for (int i = group.Count - 1; i > 0; i--)
                {
                    int swap = random.Next(i + 1);
                    string id = group[i];
                    group[i] = group[swap];
                    group[swap] = id;
                }

                int testCount = System.Math.Max(1, System.Math.Min(group.Count - 1,
                    (int)System.Math.Round(group.Count / 5.0, MidpointRounding.AwayFromZero)));
                test.AddRange(group.Take(testCount));
                training.AddRange(group.Skip(testCount));
            }

            training.Sort(StringComparer.Ordinal);
            test.Sort(StringComparer.Ordinal);
            return new DatasetSplit(training, test);
        }

        public static EvaluationResult Evaluate(
            IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, double[] Features)> samples,
            DatasetSplit split, NetworkImplementation implementation, SensorConfiguration configuration, int epochs = DefaultEpochCount,
            int seed = DefaultSeed, Action<(int CompletedEpochs, int TotalEpochs, double Loss, TimeSpan Elapsed)> progress = null,
            CancellationToken cancellationToken = default)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));
            if (split == null)
                throw new ArgumentNullException(nameof(split));
            cancellationToken.ThrowIfCancellationRequested();

            var byId = samples.ToDictionary(sample => sample.SampleId, StringComparer.Ordinal);
            var splitIds = split.TrainingIds.Concat(split.TestIds).ToArray();
            if (split.TrainingIds.Count == 0 || split.TestIds.Count == 0 || splitIds.Length != byId.Count ||
                splitIds.Distinct(StringComparer.Ordinal).Count() != splitIds.Length || splitIds.Any(id => !byId.ContainsKey(id)))
                throw new InvalidDataException("The split must cover the supplied dataset without overlap or missing samples.");

            var training = split.TrainingIds.Select(id => byId[id]).ToArray();
            var test = split.TestIds.Select(id => byId[id]).ToArray();
            int inputSize = GetInputSize(configuration);
            var testClasses = new bool[StudentNetwork.ClassCount];
            foreach (var sample in test)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (sample.ClassIndex < 0 || sample.ClassIndex >= testClasses.Length)
                    throw new InvalidDataException("Invalid class index for test sample " + sample.SampleId + ".");
                ValidateFeatures(sample.Features, inputSize, sample.SampleId);
                testClasses[sample.ClassIndex] = true;
            }
            if (testClasses.Any(represented => !represented))
                throw new InvalidDataException("The held-out subset must represent every Greek class.");

            var stopwatch = Stopwatch.StartNew();
            var model = Train(training, implementation, configuration, epochs, seed, progress, cancellationToken);
            TimeSpan trainingDuration = stopwatch.Elapsed;
            stopwatch.Restart();
            int correct = 0;
            foreach (var sample in test)
            {
                cancellationToken.ThrowIfCancellationRequested();
                model.Predict(sample.Features, out int predicted);
                if (predicted == sample.ClassIndex)
                    correct++;
            }
            cancellationToken.ThrowIfCancellationRequested();
            return new EvaluationResult(implementation, configuration, training.Length, correct, test.Length,
                trainingDuration, stopwatch.Elapsed);
        }

        public static IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, double[] Features)> Prepare(
            IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, PreprocessResult Result)> samples,
            SensorConfiguration configuration, CancellationToken cancellationToken = default)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));

            int inputSize = GetInputSize(configuration);
            var prepared = new List<(string SampleId, string WriterId, int ClassIndex, double[] Features)>(samples.Count);
            foreach (var sample in samples.OrderBy(sample => sample.SampleId, StringComparer.Ordinal))
            {
                cancellationToken.ThrowIfCancellationRequested();
                double[] features = CharacterFeatureExtractor.Extract(sample.Result, configuration);
                ValidateFeatures(features, inputSize, sample.SampleId);
                prepared.Add((sample.SampleId, sample.WriterId, sample.ClassIndex, features));
            }
            cancellationToken.ThrowIfCancellationRequested();
            return prepared.AsReadOnly();
        }

        public static TrainedModel Train(IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, double[] Features)> samples,
            NetworkImplementation implementation, SensorConfiguration configuration, int epochs = DefaultEpochCount, int seed = DefaultSeed,
            Action<(int CompletedEpochs, int TotalEpochs, double Loss, TimeSpan Elapsed)> progress = null,
            CancellationToken cancellationToken = default)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));
            if (epochs <= 0)
                throw new ArgumentOutOfRangeException(nameof(epochs));
            cancellationToken.ThrowIfCancellationRequested();

            int inputSize = GetInputSize(configuration);
            var classes = new bool[StudentNetwork.ClassCount];
            var ids = new HashSet<string>(StringComparer.Ordinal);
            var inputs = new (double[] Input, int ClassIndex)[samples.Count];
            for (int i = 0; i < inputs.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var sample = samples[i];
                if (string.IsNullOrEmpty(sample.SampleId) || !ids.Add(sample.SampleId))
                    throw new InvalidDataException("Training samples must have unique, nonempty IDs.");
                if (sample.ClassIndex < 0 || sample.ClassIndex >= classes.Length)
                    throw new InvalidDataException("Invalid class index for training sample " + sample.SampleId + ".");
                ValidateFeatures(sample.Features, inputSize, sample.SampleId);
                classes[sample.ClassIndex] = true;
                inputs[i] = ((double[])sample.Features.Clone(), sample.ClassIndex);
            }
            var missing = Enumerable.Range(0, classes.Length).Where(index => !classes[index]).Select(DatasetStore.ClassName).ToArray();
            if (missing.Length != 0)
                throw new InvalidDataException("Training needs at least one sample for each class. Missing: " + string.Join(", ", missing) + ".");

            var model = new TrainedModel(implementation, configuration, seed);
            var stopwatch = Stopwatch.StartNew();
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                model.TrainEpoch(inputs);
                cancellationToken.ThrowIfCancellationRequested();
                double loss = MeasureLoss(model, inputs);
                progress?.Invoke((model.CompletedEpochs, epochs, loss, stopwatch.Elapsed));
            }
            cancellationToken.ThrowIfCancellationRequested();
            return model;
        }

        internal static int GetInputSize(SensorConfiguration configuration)
        {
            switch (configuration)
            {
                case SensorConfiguration.S1: return 17;
                case SensorConfiguration.S2: return 34;
                case SensorConfiguration.S3: return 48;
                default: throw new ArgumentOutOfRangeException(nameof(configuration));
            }
        }

        private static void ValidateFeatures(double[] features, int inputSize, string sampleId)
        {
            if (features == null || features.Length != inputSize ||
                Array.Exists(features, value => double.IsNaN(value) || value < 0 || value > 1))
                throw new InvalidDataException("Invalid feature vector for training sample " + sampleId + ".");
        }

        private static double MeasureLoss(TrainedModel model, (double[] Input, int ClassIndex)[] samples)
        {
            double total = 0;
            foreach (var sample in samples)
            {
                var output = model.Predict(sample.Input, out _);
                for (int j = 0; j < output.Length; j++)
                {
                    if (double.IsNaN(output[j]) || double.IsInfinity(output[j]))
                        throw new InvalidOperationException("Training produced a nonfinite output.");
                    double error = (j == sample.ClassIndex ? 1.0 : 0.0) - output[j];
                    total += 0.5 * error * error;
                }
            }
            return total / samples.Length;
        }
    }
}
