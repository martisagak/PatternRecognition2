using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Xml;
using System.Xml.Linq;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms.Models
{
    internal static class ModelStore
    {
        private const int FormatVersion = 1;
        private const int FeatureSchemaVersion = 1;
        private const string ParameterOrder = "hidden-then-output;weights-neuron-then-input;biases-neuron";

        public static void Save(string path, TrainedModel model)
        {
            if (model == null)
                throw new ArgumentNullException(nameof(model));
            if (model.CompletedEpochs <= 0)
                throw new ArgumentException("Train the model before saving.", nameof(model));

            var parameters = model.ExportParameters();
            var document = new XDocument(new XElement("GreekModel",
                new XAttribute("version", FormatVersion),
                new XAttribute("implementation", model.Implementation),
                new XAttribute("sensor", model.Configuration),
                new XAttribute("featureSchemaVersion", FeatureSchemaVersion),
                new XElement("Architecture",
                    new XAttribute("input", model.InputSize),
                    new XAttribute("hidden", TrainedModel.HiddenSize),
                    new XAttribute("output", StudentNetwork.ClassCount)),
                CreateClassOrder(),
                new XElement("Training",
                    new XAttribute("activation", "sigmoid"),
                    new XAttribute("slope", TrainedModel.SigmoidSlope),
                    new XAttribute("learningRate", TrainedModel.LearningRate),
                    new XAttribute("momentum", TrainedModel.Momentum),
                    new XAttribute("seed", model.Seed),
                    new XAttribute("completedEpochs", model.CompletedEpochs)),
                new XElement("Parameters",
                    new XAttribute("order", ParameterOrder),
                    new XElement("Weights", SerializeParameters(parameters.Weights)),
                    new XElement("Biases", SerializeParameters(parameters.Biases)))));

            string destination = Path.GetFullPath(path);
            string temporary = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
            bool staged = false;
            try
            {
                using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    staged = true;
                    document.Save(stream);
                    stream.Flush(true);
                }

                if (File.Exists(destination))
                    File.Replace(temporary, destination, null);
                else
                    File.Move(temporary, destination);
            }
            finally
            {
                if (staged && File.Exists(temporary))
                    File.Delete(temporary);
            }
        }

        public static TrainedModel Load(string path)
        {
            var settings = new XmlReaderSettings
            {
                DtdProcessing = DtdProcessing.Prohibit,
                XmlResolver = null,
                MaxCharactersInDocument = 512 * 1024
            };
            try
            {
                using (var stream = File.OpenRead(path))
                using (var reader = XmlReader.Create(stream, settings))
                    return Restore(XDocument.Load(reader).Root);
            }
            catch (Exception error) when (error is XmlException || error is FormatException || error is OverflowException)
            {
                throw new InvalidDataException("Invalid model XML or numeric value.", error);
            }
        }

        private static TrainedModel Restore(XElement root)
        {
            if (root == null || root.Name != "GreekModel" || ReadInt(root, "version") != FormatVersion)
                throw new InvalidDataException("Unsupported model format version.");
            if (ReadInt(root, "featureSchemaVersion") != FeatureSchemaVersion)
                throw new InvalidDataException("Unsupported feature schema version.");

            var implementation = ReadEnum<NetworkImplementation>(root, "implementation");
            var configuration = ReadEnum<SensorConfiguration>(root, "sensor");
            int inputSize = ModelTrainer.GetInputSize(configuration);
            var architecture = RequiredElement(root, "Architecture");
            if (ReadInt(architecture, "input") != inputSize ||
                ReadInt(architecture, "hidden") != TrainedModel.HiddenSize ||
                ReadInt(architecture, "output") != StudentNetwork.ClassCount)
                throw new InvalidDataException("The architecture does not match the sensor configuration and class count.");

            ValidateClassOrder(RequiredElement(root, "ClassOrder"));

            var training = RequiredElement(root, "Training");
            if (RequiredAttribute(training, "activation") != "sigmoid" ||
                ReadDouble(training, "slope") != TrainedModel.SigmoidSlope ||
                ReadDouble(training, "learningRate") != TrainedModel.LearningRate ||
                ReadDouble(training, "momentum") != TrainedModel.Momentum)
                throw new InvalidDataException("Unsupported activation or training settings.");
            int seed = ReadInt(training, "seed");
            int epochs = ReadInt(training, "completedEpochs");
            if (epochs <= 0)
                throw new InvalidDataException("The model must have at least one completed epoch.");

            var parameters = RequiredElement(root, "Parameters");
            if (RequiredAttribute(parameters, "order") != ParameterOrder)
                throw new InvalidDataException("Unsupported parameter order.");
            double[] weights = ReadParameters(parameters, "Weights", TrainedModel.HiddenSize * (inputSize + StudentNetwork.ClassCount));
            double[] biases = ReadParameters(parameters, "Biases", TrainedModel.HiddenSize + StudentNetwork.ClassCount);
            return new TrainedModel(implementation, configuration, seed, epochs, (weights, biases));
        }

        private static XElement CreateClassOrder() => new XElement("ClassOrder",
            Enumerable.Range(0, StudentNetwork.ClassCount).Select(index => new XElement("Class",
                new XAttribute("index", index), new XAttribute("symbol", DatasetStore.Symbol(index)),
                new XAttribute("name", DatasetStore.ClassName(index)))));

        private static void ValidateClassOrder(XElement order)
        {
            var classes = order.Elements().ToArray();
            if (classes.Length != StudentNetwork.ClassCount)
                throw new InvalidDataException("The Greek class count does not match this application.");
            for (int index = 0; index < classes.Length; index++)
            {
                var entry = classes[index];
                if (entry.Name != "Class" || ReadInt(entry, "index") != index ||
                    RequiredAttribute(entry, "symbol") != DatasetStore.Symbol(index) ||
                    RequiredAttribute(entry, "name") != DatasetStore.ClassName(index))
                    throw new InvalidDataException("The Greek class order does not match this application.");
            }
        }

        private static string SerializeParameters(double[] values) =>
            string.Join(" ", values.Select(value => value.ToString("G17", CultureInfo.InvariantCulture)));

        private static double[] ReadParameters(XElement parent, string name, int count)
        {
            XElement element = RequiredElement(parent, name);
            string[] tokens = element.Value.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
            if (element.HasElements || tokens.Length != count)
                throw new InvalidDataException("Incorrect " + name + " count.");
            double[] values = tokens.Select(XmlConvert.ToDouble).ToArray();
            if (Array.Exists(values, value => double.IsNaN(value) || double.IsInfinity(value)))
                throw new InvalidDataException(name + " must contain only finite numbers.");
            return values;
        }

        private static XElement RequiredElement(XElement parent, string name)
        {
            var elements = parent.Elements(name).Take(2).ToArray();
            if (elements.Length != 1)
                throw new InvalidDataException("Expected one " + name + " element.");
            return elements[0];
        }

        private static string RequiredAttribute(XElement element, string name) =>
            (string)element.Attribute(name) ?? throw new InvalidDataException("Missing model attribute: " + name + ".");

        private static int ReadInt(XElement element, string name) => XmlConvert.ToInt32(RequiredAttribute(element, name));

        private static double ReadDouble(XElement element, string name) => XmlConvert.ToDouble(RequiredAttribute(element, name));

        private static T ReadEnum<T>(XElement element, string name) where T : struct
        {
            string value = RequiredAttribute(element, name);
            if (!Enum.TryParse(value, out T parsed) || Enum.GetName(typeof(T), parsed) != value)
                throw new InvalidDataException("Unsupported model " + name + ": " + value + ".");
            return parsed;
        }
    }
}
