using System;
using System.Collections.Generic;
using System.Diagnostics;
using AForge.Neuro;
using AForge.Neuro.Learning;

namespace AForge.WindowsForms.Models
{
    public sealed class AForgeMlpClassifier
    {
        private readonly int inputSize;
        private readonly ActivationNetwork network;
        private readonly BackPropagationLearning teacher;

        public event Action<double, double, TimeSpan> TrainProgress;

        public AForgeMlpClassifier(int inputSize) : this(inputSize, 24)
        {
        }

        internal AForgeMlpClassifier(int inputSize, int hiddenSize)
        {
            if (inputSize <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputSize));
            if (hiddenSize <= 0)
                throw new ArgumentOutOfRangeException(nameof(hiddenSize));

            this.inputSize = inputSize;
            network = new ActivationNetwork(new SigmoidFunction(1.0), inputSize, hiddenSize, StudentNetwork.ClassCount);
            teacher = new BackPropagationLearning(network)
            {
                LearningRate = 0.3,
                Momentum = 0
            };
        }

        public double[] Predict(double[] input, out int classIndex)
        {
            ValidateInput(input);
            double[] output = network.Compute(input);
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
            foreach (var layer in network.Layers)
                foreach (ActivationNeuron neuron in layer.Neurons)
                {
                    Array.Copy(neuron.Weights, 0, exportedWeights, weight, neuron.Weights.Length);
                    weight += neuron.Weights.Length;
                    exportedBiases[bias++] = neuron.Threshold;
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
            foreach (var layer in network.Layers)
                foreach (ActivationNeuron neuron in layer.Neurons)
                {
                    Array.Copy(values, weight, neuron.Weights, 0, neuron.Weights.Length);
                    weight += neuron.Weights.Length;
                    neuron.Threshold = offsets[bias++];
                }
        }

        private (int Weights, int Biases) GetParameterCounts()
        {
            int weightCount = 0, biasCount = 0;
            foreach (var layer in network.Layers)
                foreach (var neuron in layer.Neurons)
                {
                    weightCount += neuron.Weights.Length;
                    biasCount++;
                }
            return (weightCount, biasCount);
        }

        private static bool IsNonfinite(double value) => double.IsNaN(value) || double.IsInfinity(value);

        public double Train(double[] input, int classIndex)
        {
            ValidateInput(input);
            double[] target = CreateTarget(classIndex);
            teacher.Run(input, target);
            return MeasureLoss(input, target);
        }

        public double TrainOnDataSet(IReadOnlyList<(double[] Input, int ClassIndex)> samples, int epochsCount)
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));
            if (samples.Count == 0)
                throw new ArgumentException("At least one training sample is required.", nameof(samples));
            if (epochsCount <= 0)
                throw new ArgumentOutOfRangeException(nameof(epochsCount));

            var inputs = new double[samples.Count][];
            var targets = new double[inputs.Length][];
            for (int i = 0; i < inputs.Length; i++)
            {
                var sample = samples[i];
                ValidateInput(sample.Input);
                inputs[i] = sample.Input;
                targets[i] = CreateTarget(sample.ClassIndex);
            }

            var stopwatch = Stopwatch.StartNew();
            double loss = 0;
            for (int epoch = 0; epoch < epochsCount; epoch++)
            {
                teacher.RunEpoch(inputs, targets);

                double totalLoss = 0;
                for (int i = 0; i < inputs.Length; i++)
                    totalLoss += MeasureLoss(inputs[i], targets[i]);

                loss = totalLoss / inputs.Length;
                TrainProgress?.Invoke((double)(epoch + 1) / epochsCount, loss, stopwatch.Elapsed);
            }

            return loss;
        }

        private double MeasureLoss(double[] input, double[] target)
        {
            double[] output = network.Compute(input);
            double loss = 0;
            for (int j = 0; j < output.Length; j++)
            {
                double difference = target[j] - output[j];
                loss += 0.5 * difference * difference;
            }
            return loss;
        }

        private static double[] CreateTarget(int classIndex)
        {
            if (classIndex < 0 || classIndex >= StudentNetwork.ClassCount)
                throw new ArgumentOutOfRangeException(nameof(classIndex));

            var target = new double[StudentNetwork.ClassCount];
            target[classIndex] = 1.0;
            return target;
        }

        private void ValidateInput(double[] input)
        {
            if (input == null)
                throw new ArgumentNullException(nameof(input));
            if (input.Length != inputSize)
                throw new ArgumentException("The feature vector must match the input layer size.", nameof(input));
            foreach (double value in input)
                if (double.IsNaN(value) || double.IsInfinity(value))
                    throw new ArgumentException("Feature values must be finite.", nameof(input));
        }
    }
}
