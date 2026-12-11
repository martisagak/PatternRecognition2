using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace AForge.WindowsForms
{
    public enum GreekCharacter
    {
        Alpha = 0,
        Gamma = 1,
        Delta = 2,
        Theta = 3,
        Xi = 4,
        Pi = 5,
        Sigma = 6,
        Phi = 7,
        Psi = 8,
        Omega = 9
    }

    public class StudentNetwork
    {
        public const int ClassCount = 10;
        private const double LearningRate = 0.3;
        private const int MaxSampleUpdates = 10000;
        
        //выходы нейронов каждого слоя yi
        private readonly double[][] activations;
        //ошибки нейронов дельтаi
        private readonly double[][] deltas;
        //веса связей: номер слоя - номер нейрона предыдущего слоя - номер текущего - wij
        private readonly double[][][] weights;
        //смещения нейронов
        private readonly double[][] biases;

        public event Action<double, double, TimeSpan> TrainProgress;

        public StudentNetwork(int[] structure, int? seed = null)
        {
            if (structure == null)
                throw new ArgumentNullException(nameof(structure));
            if (structure.Length < 2 || structure[structure.Length - 1] != ClassCount)
                throw new ArgumentException("The network requires an input layer and ten outputs.", nameof(structure));
            foreach (int size in structure)
                if (size <= 0)
                    throw new ArgumentException("Layer sizes must be positive.", nameof(structure));

            activations = new double[structure.Length][];
            deltas = new double[structure.Length][];
            weights = new double[structure.Length][][];
            biases = new double[structure.Length][];
            activations[0] = new double[structure[0]];

            var random = seed.HasValue ? new Random(seed.Value) : new Random();
            for (int layer = 1; layer < structure.Length; layer++)
            {
                int inputs = structure[layer - 1];
                int neurons = structure[layer];
                activations[layer] = new double[neurons];
                deltas[layer] = new double[neurons];
                biases[layer] = new double[neurons];
                weights[layer] = new double[inputs][];

                double scale = 1.0 / System.Math.Sqrt(inputs);
                for (int i = 0; i < inputs; i++)
                {
                    weights[layer][i] = new double[neurons];
                    for (int j = 0; j < neurons; j++)
                        weights[layer][i][j] = (2.0 * random.NextDouble() - 1.0) * scale;
                }
            }
        }

        public int Train(double[] input, int classIndex, double acceptableError)
        {
            ValidateSample(input, classIndex);
            ValidateAcceptableError(acceptableError);

            int updates = 0;
            double error;
            do
            {
                error = TrainStep(input, classIndex);
                updates++;
            }
            while (updates < MaxSampleUpdates && error > acceptableError);

            return updates;
        }

        public double TrainOnDataSet(IReadOnlyList<(double[] Input, int ClassIndex)> samples, int epochsCount, double acceptableError)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));
            if (samples.Count == 0)
                throw new ArgumentException("At least one training sample is required.", nameof(samples));
            if (epochsCount <= 0)
                throw new ArgumentOutOfRangeException(nameof(epochsCount));
            ValidateAcceptableError(acceptableError);
            int count = samples.Count;
            for (int i = 0; i < count; i++)
                ValidateSample(samples[i].Input, samples[i].ClassIndex);

            var stopWatch = Stopwatch.StartNew();
            double error = double.PositiveInfinity;

            for (int epoch = 1; epoch <= epochsCount; epoch++)
            {
                double totalError = 0;
                for (int i = 0; i < count; i++)
                {
                    var sample = samples[i];
                    totalError += TrainStep(sample.Input, sample.ClassIndex);
                }

                error = totalError / count;
                if (error <= acceptableError || epoch == epochsCount)
                    break;

                TrainProgress?.Invoke((double)epoch / epochsCount, error, stopWatch.Elapsed);
            }

            TrainProgress?.Invoke(1.0, error, stopWatch.Elapsed);
            return error;
        }

        //посылаем входные данные - возвращаем выходные последнего слоя
        public double[] Predict(double[] input, out int classIndex)
        {
            ValidateInput(input);
            Forward(input);
            double[] output = activations[activations.Length - 1];
            classIndex = 0;
            for (int j = 1; j < output.Length; j++)
                if (output[j] > output[classIndex])
                    classIndex = j;

            return (double[])output.Clone();
        }

        internal (double[] Weights, double[] Biases) ExportParameters()
        {
            var counts = GetParameterCounts();
            var exportedWeights = new double[counts.Weights];
            var exportedBiases = new double[counts.Biases];
            int weight = 0, bias = 0;
            for (int layer = 1; layer < weights.Length; layer++)
                for (int neuron = 0; neuron < biases[layer].Length; neuron++)
                {
                    for (int input = 0; input < weights[layer].Length; input++)
                        exportedWeights[weight++] = weights[layer][input][neuron];
                    exportedBiases[bias++] = biases[layer][neuron];
                }
            return (exportedWeights, exportedBiases);
        }

        internal void ImportParameters(double[] values, double[] offsets)
        {
            var counts = GetParameterCounts();
            if (values == null || offsets == null || values.Length != counts.Weights || offsets.Length != counts.Biases ||
                Array.Exists(values, IsNonfinite) || Array.Exists(offsets, IsNonfinite))
                throw new ArgumentException("Model parameters must be finite and match the network dimensions.");

            int weight = 0, bias = 0;
            for (int layer = 1; layer < weights.Length; layer++)
                for (int neuron = 0; neuron < biases[layer].Length; neuron++)
                {
                    for (int input = 0; input < weights[layer].Length; input++)
                        weights[layer][input][neuron] = values[weight++];
                    biases[layer][neuron] = offsets[bias++];
                }
        }

        private (int Weights, int Biases) GetParameterCounts()
        {
            int weightCount = 0, biasCount = 0;
            for (int layer = 1; layer < weights.Length; layer++)
            {
                weightCount += weights[layer].Length * biases[layer].Length;
                biasCount += biases[layer].Length;
            }
            return (weightCount, biasCount);
        }

        private static bool IsNonfinite(double value) => double.IsNaN(value) || double.IsInfinity(value);

        private void ValidateInput(double[] input)
        {
            if (input == null)
                throw new ArgumentNullException(nameof(input));
            if (input.Length != activations[0].Length)
                throw new ArgumentException("The feature vector must match the input layer size.", nameof(input));
            foreach (double value in input)
                if (double.IsNaN(value) || double.IsInfinity(value))
                    throw new ArgumentException("Feature values must be finite.", nameof(input));
        }

        private void ValidateSample(double[] input, int classIndex)
        {
            ValidateInput(input);
            if (classIndex < 0 || classIndex >= ClassCount)
                throw new ArgumentOutOfRangeException(nameof(classIndex));
        }

        private static void ValidateAcceptableError(double acceptableError)
        {
            if (double.IsNaN(acceptableError) || double.IsInfinity(acceptableError) || acceptableError < 0)
                throw new ArgumentOutOfRangeException(nameof(acceptableError));
        }

        //прямое распространение сигнала
        private void Forward(double[] input)
        {
            Array.Copy(input, activations[0], input.Length);

            for (int layer = 1; layer < activations.Length; layer++)
            {
                for (int j = 0; j < activations[layer].Length; j++)
                {
                    double sum = biases[layer][j];
                    //умножаем выход предыдущего нейрона на вес связи и прибавляем результат к общей сумме
                    for (int i = 0; i < activations[layer - 1].Length; i++)
                        sum += activations[layer - 1][i] * weights[layer][i][j];

                    activations[layer][j] = 1.0 / (1.0 + System.Math.Exp(-sum));
                }
            }
        }

        private double TrainStep(double[] input, int classIndex)
        {
            Forward(input);

            //индекс выходного слоя
            int last = activations.Length - 1;
            double error = 0;

            for (int j = 0; j < activations[last].Length; j++)
            {
                //выход текущего нейрона
                double y = activations[last][j];
                //правильный ответ?
                double target = j == classIndex ? 1.0 : 0.0;

                double difference = target - y;
                deltas[last][j] = y * (1.0 - y) * difference;
                error += 0.5 * difference * difference;
            }

            //обратное распространение ошибки через скрытые слои: от последнего скрытого до первого скрытого
            for (int layer = last - 1; layer > 0; layer--)
            {
                for (int j = 0; j < activations[layer].Length; j++)
                {
                    //сумма влияния ошибок следующего слоя
                    double sum = 0;
                    for (int k = 0; k < deltas[layer + 1].Length; k++)
                        sum += deltas[layer + 1][k] * weights[layer + 1][j][k];

                    double y = activations[layer][j];
                    deltas[layer][j] = y * (1.0 - y) * sum;
                }
            }

            //корректировка весов
            for (int layer = 1; layer <= last; layer++)
            {
                for (int j = 0; j < deltas[layer].Length; j++)
                {
                    double change = LearningRate * deltas[layer][j];
                    for (int i = 0; i < activations[layer - 1].Length; i++)
                        weights[layer][i][j] += change * activations[layer - 1][i];

                    biases[layer][j] += change;
                }
            }

            return error;
        }
    }
}
