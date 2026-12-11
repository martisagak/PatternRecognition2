using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms.Dataset
{
    internal sealed class DatasetStore
    {
        private const string Header = "SampleId,ClassIndex,Symbol,ClassName,WriterId,RelativeImagePath,CreatedUtc,BoundsX,BoundsY,BoundsWidth,BoundsHeight,RoiX,RoiY,RoiWidth,RoiHeight";
        private const string Symbols = "ΑΓΔΘΞΠΣΦΨΩ";
        private static readonly CultureInfo Culture = CultureInfo.InvariantCulture;
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false, true);
        private readonly string root;

        internal sealed class Inspection
        {
            public readonly int[,] Counts = new int[3, StudentNetwork.ClassCount];
            public readonly List<string> Issues = new List<string>();
            public string SavedId { get; set; }
        }

        private sealed class Sample
        {
            public string Id;
            public int ClassIndex;
            public string Writer;
            public DateTime CreatedUtc;
            public Rectangle Bounds;
            public Rectangle Roi;
            public byte[] Mask;
            public string RelativePath => "Originals/" + ClassFolder(ClassIndex) + "/" + Id + ".png";
            public PreprocessResult Result => new PreprocessResult(PreprocessStatus.Success, Roi, null, Bounds, Mask);
        }

        public DatasetStore(string root)
        {
            if (string.IsNullOrWhiteSpace(root))
                throw new ArgumentException("Select a dataset directory.", nameof(root));
            this.root = Path.GetFullPath(root);
        }

        public static string Symbol(int classIndex) => Symbols[classIndex].ToString();

        public static string ClassName(int classIndex) => ((GreekCharacter)classIndex).ToString();

        private static string ClassFolder(int classIndex) => classIndex.ToString("00", Culture) + "_" + ClassName(classIndex);

        private string MetadataPath => Path.Combine(root, "metadata.csv");

        public static bool CanSave(PreprocessResult result)
        {
            return result != null && result.Status == PreprocessStatus.Success &&
                result.CharacterBounds.HasValue && result.Roi.HasValue &&
                ValidGeometry(result.CharacterBounds.Value, result.Roi.Value) &&
                result.Mask != null && result.Mask.Length == CharacterPreprocessor.CanvasSize * CharacterPreprocessor.CanvasSize &&
                Array.IndexOf(result.Mask, (byte)1) >= 0 && Array.TrueForAll(result.Mask, value => value <= 1);
        }

        public Inspection Inspect()
        {
            using (LockDataset())
                return ReadDataset(out _, out _);
        }

        public IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, PreprocessResult Result)> LoadForTraining(
            out IReadOnlyList<string> warnings)
        {
            if (!Directory.Exists(root))
                throw new DirectoryNotFoundException("Dataset directory not found: " + root);

            using (LockDataset())
            {
                var inspection = ReadDataset(out var samples, out bool invalidMetadata);
                RequireValidMetadata(inspection, invalidMetadata);
                warnings = inspection.Issues.AsReadOnly();
                return samples.Select(sample => (sample.Id, sample.Writer, sample.ClassIndex, sample.Result)).ToList().AsReadOnly();
            }
        }

        public Inspection Save(PreprocessResult result, int classIndex, string writer)
        {
            if (classIndex < 0 || classIndex >= StudentNetwork.ClassCount)
                throw new ArgumentOutOfRangeException(nameof(classIndex));
            if (WriterIndex(writer) < 0)
                throw new ArgumentException("Select writer W1, W2, or W3.", nameof(writer));
            if (!CanSave(result))
                throw new ArgumentException("Only a valid normalized sample with source bounds and ROI can be saved.", nameof(result));

            var sample = new Sample
            {
                Id = Guid.NewGuid().ToString("N"),
                ClassIndex = classIndex,
                Writer = writer,
                CreatedUtc = DateTime.UtcNow,
                Bounds = result.CharacterBounds.Value,
                Roi = result.Roi.Value,
                Mask = (byte[])result.Mask.Clone()
            };

            using (LockDataset())
            {
                var inspection = ReadDataset(out var samples, out bool invalidMetadata);
                RequireValidMetadata(inspection, invalidMetadata);
                for (int i = 0; i < StudentNetwork.ClassCount; i++)
                    Directory.CreateDirectory(Path.Combine(root, "Originals", ClassFolder(i)));

                string destination = Path.Combine(root, sample.RelativePath);
                string stagedImage = destination + ".tmp";
                bool staged = false;
                bool published = false;
                try
                {
                    using (var stream = new FileStream(stagedImage, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    {
                        staged = true;
                        using (var preview = sample.Result.CreatePreview())
                            preview.Save(stream, ImageFormat.Png);
                        stream.Flush(true);
                    }
                    File.Move(stagedImage, destination);
                    published = true;

                    WriteAtomic(MetadataPath, output =>
                    {
                        output.WriteLine(Header);
                        foreach (var existing in samples)
                            WriteSampleRow(output, existing);
                        WriteSampleRow(output, sample);
                    });
                }
                catch (Exception error)
                {
                    try
                    {
                        if (published)
                            File.Delete(destination);
                        else if (staged)
                            File.Delete(stagedImage);
                    }
                    catch (Exception cleanup)
                    {
                        throw new IOException("Sample save failed and its image could not be cleaned up.", new AggregateException(error, cleanup));
                    }
                    throw;
                }

                inspection.Counts[WriterIndex(writer), classIndex]++;
                inspection.SavedId = sample.Id;
                return inspection;
            }
        }

        public Inspection ExportFeatures()
        {
            using (LockDataset())
            {
                var inspection = ReadDataset(out var samples, out bool invalidMetadata);
                RequireValidMetadata(inspection, invalidMetadata);
                WriteAtomic(Path.Combine(root, "features.csv"), output =>
                {
                    var names = new List<string> { "SampleId", "ClassIndex", "WriterId" };
                    foreach (var config in new[] { (Name: "S1", Length: 17), (Name: "S2", Length: 34), (Name: "S3", Length: 48) })
                        for (int i = 0; i < config.Length; i++)
                            names.Add(config.Name + "_" + i.ToString("00", Culture));
                    WriteRow(output, names);
                    foreach (var sample in samples)
                    {
                        var result = sample.Result;
                        var values = new List<string> { sample.Id, sample.ClassIndex.ToString(Culture), sample.Writer };
                        foreach (var config in new[] { SensorConfiguration.S1, SensorConfiguration.S2, SensorConfiguration.S3 })
                            values.AddRange(CharacterFeatureExtractor.Extract(result, config).Select(value => value.ToString("G17", Culture)));
                        WriteRow(output, values);
                    }
                });
                return inspection;
            }
        }

        private FileStream LockDataset()
        {
            Directory.CreateDirectory(root);
            return new FileStream(Path.Combine(root, ".dataset.lock"), FileMode.OpenOrCreate,
                FileAccess.ReadWrite, FileShare.None, 4096, FileOptions.DeleteOnClose);
        }

        private static void RequireValidMetadata(Inspection inspection, bool invalidMetadata)
        {
            if (invalidMetadata)
                throw new InvalidDataException("Resolve dataset inconsistencies before writing: " + inspection.Issues[0]);
        }

        private Inspection ReadDataset(out List<Sample> samples, out bool invalidMetadata)
        {
            var inspection = new Inspection();
            var records = new List<Sample>();
            samples = new List<Sample>();
            if (File.Exists(MetadataPath))
            {
                using (var reader = new StreamReader(MetadataPath, Utf8))
                {
                    var rows = ReadCsv(reader).GetEnumerator();
                    using (rows)
                    {
                        if (!rows.MoveNext() || !rows.Current.SequenceEqual(Header.Split(',')))
                            throw new InvalidDataException("metadata.csv has an invalid or missing header.");
                        int row = 1;
                        while (rows.MoveNext())
                        {
                            row++;
                            try { records.Add(ParseSample(rows.Current)); }
                            catch (Exception error) when (error is FormatException || error is OverflowException)
                            { inspection.Issues.Add("Metadata record " + row + ": " + error.Message); }
                        }
                    }
                }
            }

            var duplicateIds = new HashSet<string>(records.GroupBy(sample => sample.Id)
                .Where(group => group.Count() > 1).Select(group => group.Key), StringComparer.OrdinalIgnoreCase);
            foreach (string id in duplicateIds)
                inspection.Issues.Add("Duplicate sample ID: " + id);

            foreach (var sample in records)
            {
                if (duplicateIds.Contains(sample.Id))
                    continue;
                try
                {
                    sample.Mask = ReadMask(Path.Combine(root, sample.RelativePath));
                    samples.Add(sample);
                    inspection.Counts[WriterIndex(sample.Writer), sample.ClassIndex]++;
                }
                catch (Exception error) when (error is IOException || error is InvalidDataException ||
                    error is UnauthorizedAccessException || error is ArgumentException || error is ExternalException)
                {
                    inspection.Issues.Add(sample.RelativePath + ": " + error.Message);
                }
            }

            invalidMetadata = inspection.Issues.Count != 0;
            var referenced = new HashSet<string>(records.Select(sample => Path.GetFullPath(Path.Combine(root, sample.RelativePath))),
                StringComparer.OrdinalIgnoreCase);
            string originals = Path.Combine(root, "Originals");
            if (Directory.Exists(originals))
            {
                foreach (string image in Directory.EnumerateFiles(originals, "*.png", SearchOption.AllDirectories))
                    if (!referenced.Contains(image))
                        inspection.Issues.Add("Image without a metadata record: " + image);
                foreach (string temp in Directory.EnumerateFiles(originals, "*.png.tmp", SearchOption.AllDirectories))
                    inspection.Issues.Add("Unfinished image: " + temp);
            }
            foreach (string temp in Directory.EnumerateFiles(root, "metadata.csv.*.tmp"))
                inspection.Issues.Add("Unfinished metadata: " + temp);
            return inspection;
        }

        private static Sample ParseSample(string[] fields)
        {
            if (fields.Length != 15 || !Guid.TryParseExact(fields[0], "N", out var id) || fields[0] != id.ToString("N"))
                throw new FormatException("Invalid field count or sample ID.");
            int classIndex = ReadInt(fields[1]);
            if (classIndex < 0 || classIndex >= StudentNetwork.ClassCount ||
                fields[2] != Symbol(classIndex) || fields[3] != ClassName(classIndex) || WriterIndex(fields[4]) < 0)
                throw new FormatException("Invalid class or writer.");
            if (!DateTime.TryParseExact(fields[6], "o", Culture, DateTimeStyles.RoundtripKind, out var created) ||
                created.Kind != DateTimeKind.Utc)
                throw new FormatException("Invalid UTC timestamp.");

            var sample = new Sample
            {
                Id = fields[0], ClassIndex = classIndex, Writer = fields[4], CreatedUtc = created,
                Bounds = ReadRectangle(fields, 7), Roi = ReadRectangle(fields, 11)
            };
            if (!ValidGeometry(sample.Bounds, sample.Roi))
                throw new FormatException("Invalid source bounds or ROI.");
            if (fields[5] != sample.RelativePath)
                throw new FormatException("The relative image path does not match the sample ID and class.");
            return sample;
        }

        private static Rectangle ReadRectangle(string[] fields, int start) =>
            new Rectangle(ReadInt(fields[start]), ReadInt(fields[start + 1]), ReadInt(fields[start + 2]), ReadInt(fields[start + 3]));

        private static int ReadInt(string value) => int.Parse(value, NumberStyles.AllowLeadingSign, Culture);

        private static int WriterIndex(string writer) => writer == "W1" ? 0 : writer == "W2" ? 1 : writer == "W3" ? 2 : -1;

        private static bool ValidRectangle(Rectangle rect) => rect.X >= 0 && rect.Y >= 0 && rect.Width > 0 && rect.Height > 0 &&
            (long)rect.X + rect.Width <= int.MaxValue && (long)rect.Y + rect.Height <= int.MaxValue;

        private static bool ValidGeometry(Rectangle bounds, Rectangle roi) =>
            ValidRectangle(bounds) && ValidRectangle(roi) && roi.Contains(bounds);

        private static byte[] ReadMask(string path)
        {
            using (var stream = File.OpenRead(path))
            using (var bitmap = new Bitmap(stream))
            {
                int size = CharacterPreprocessor.CanvasSize;
                if (bitmap.RawFormat.Guid != ImageFormat.Png.Guid || bitmap.Width != size || bitmap.Height != size)
                    throw new InvalidDataException("Expected a 100×100 PNG.");
                var mask = new byte[size * size];
                int black = Color.Black.ToArgb();
                int white = Color.White.ToArgb();
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                    {
                        int value = bitmap.GetPixel(x, y).ToArgb();
                        if (value != black && value != white)
                            throw new InvalidDataException("PNG pixels must be opaque black or white.");
                        mask[y * size + x] = value == black ? (byte)1 : (byte)0;
                    }
                if (Array.IndexOf(mask, (byte)1) < 0)
                    throw new InvalidDataException("The PNG contains no foreground ink.");
                return mask;
            }
        }

        private static void WriteSampleRow(TextWriter output, Sample sample)
        {
            var fields = new List<string>
            {
                sample.Id, sample.ClassIndex.ToString(Culture), Symbol(sample.ClassIndex), ClassName(sample.ClassIndex),
                sample.Writer, sample.RelativePath, sample.CreatedUtc.ToString("o", Culture)
            };
            var b = sample.Bounds;
            var r = sample.Roi;
            fields.AddRange(new[] { b.X, b.Y, b.Width, b.Height, r.X, r.Y, r.Width, r.Height }.Select(value => value.ToString(Culture)));
            WriteRow(output, fields);
        }

        private static void WriteAtomic(string path, Action<TextWriter> write)
        {
            string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            bool staged = false;
            try
            {
                using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    staged = true;
                    using (var output = new StreamWriter(stream, Utf8, 4096, true))
                    {
                        write(output);
                        output.Flush();
                        stream.Flush(true);
                    }
                }
                if (File.Exists(path))
                    File.Replace(temporary, path, null);
                else
                    File.Move(temporary, path);
                staged = false;
            }
            finally
            {
                if (staged)
                    File.Delete(temporary);
            }
        }

        private static void WriteRow(TextWriter output, IEnumerable<string> values) =>
            output.WriteLine(string.Join(",", values.Select(value =>
                value.IndexOfAny(new[] { ',', '"', '\r', '\n' }) < 0 ? value : "\"" + value.Replace("\"", "\"\"") + "\"")));

        private static IEnumerable<string[]> ReadCsv(TextReader reader)
        {
            var fields = new List<string>();
            var field = new StringBuilder();
            bool quoted = false, closedQuote = false;
            int next;
            while ((next = reader.Read()) != -1)
            {
                char ch = (char)next;
                if (quoted)
                {
                    if (ch != '"') field.Append(ch);
                    else if (reader.Peek() == '"') field.Append((char)reader.Read());
                    else { quoted = false; closedQuote = true; }
                }
                else if (ch == ',' || ch == '\r' || ch == '\n')
                {
                    fields.Add(field.ToString());
                    field.Clear();
                    closedQuote = false;
                    if (ch != ',')
                    {
                        if (ch == '\r' && reader.Peek() == '\n') reader.Read();
                        yield return fields.ToArray();
                        fields.Clear();
                    }
                }
                else if (ch == '"' && field.Length == 0 && !closedQuote)
                    quoted = true;
                else if (ch == '"' || closedQuote)
                    throw new InvalidDataException("metadata.csv contains an invalid quoted field.");
                else
                    field.Append(ch);
            }
            if (quoted)
                throw new InvalidDataException("metadata.csv ends inside a quoted field.");
            if (fields.Count != 0 || field.Length != 0 || closedQuote)
            {
                fields.Add(field.ToString());
                yield return fields.ToArray();
            }
        }
    }
}
