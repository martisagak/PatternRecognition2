using System;
using System.Drawing;

namespace AForge.WindowsForms.Preprocessing
{
    public enum SensorConfiguration
    {
        S1,
        S2,
        S3
    }

    public static class CharacterFeatureExtractor
    {
        private const int Size = CharacterPreprocessor.CanvasSize;
        private static readonly int[] EightBands = { 0, 12, 25, 37, 50, 62, 75, 87, 100 };
        private static readonly int[] SixteenBands = { 0, 6, 12, 18, 25, 31, 37, 43, 50, 56, 62, 68, 75, 81, 87, 93, 100 };

        public static double[] Extract(PreprocessResult result, SensorConfiguration configuration)
        {
            if (result == null)
                throw new ArgumentNullException(nameof(result));
            if (result.Status != PreprocessStatus.Success)
                throw new ArgumentException("Feature extraction requires a successful preprocessing result.", nameof(result));

            int featureCount;
            switch (configuration)
            {
                case SensorConfiguration.S1:
                    featureCount = 17;
                    break;
                case SensorConfiguration.S2:
                    featureCount = 34;
                    break;
                case SensorConfiguration.S3:
                    featureCount = 48;
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(configuration));
            }

            byte[] mask = result.Mask;
            if (mask == null || mask.Length != Size * Size)
                throw new ArgumentException("The binary mask must contain 10,000 pixels.", nameof(result));

            var rowTransitions = new int[Size];
            var columnTransitions = new int[Size];
            var rowInk = new int[Size];
            var columnInk = new int[Size];
            int totalInk = 0;
            for (int y = 0; y < Size; y++)
                for (int x = 0; x < Size; x++)
                {
                    int index = y * Size + x;
                    byte value = mask[index];
                    if (value > 1)
                        throw new ArgumentException("The mask must contain only 0 (background) or 1 (ink).", nameof(result));

                    rowInk[y] += value;
                    columnInk[x] += value;
                    totalInk += value;
                    if (x > 0 && value != mask[index - 1])
                        rowTransitions[y]++;
                    if (y > 0 && value != mask[index - Size])
                        columnTransitions[x]++;
                }

            if (totalInk == 0)
                throw new ArgumentException("The mask must contain foreground ink.", nameof(result));

            var features = new double[featureCount];
            int[] transitionBands = configuration == SensorConfiguration.S1 ? EightBands : SixteenBands;
            WriteBands(rowTransitions, transitionBands, Size - 1, features, 0);
            WriteBands(columnTransitions, transitionBands, Size - 1, features, transitionBands.Length - 1);

            if (configuration == SensorConfiguration.S1)
                features[16] = totalInk / (double)(Size * Size);
            else if (configuration == SensorConfiguration.S2)
            {
                features[32] = totalInk / (double)(Size * Size);
                features[33] = GetAspectRatio(result);
            }
            else
            {
                WriteBands(rowInk, EightBands, Size, features, 32);
                WriteBands(columnInk, EightBands, Size, features, 40);
            }

            return features;
        }

        private static void WriteBands(int[] counts, int[] boundaries, int samplesPerLine, double[] features, int offset)
        {
            for (int band = 0; band < boundaries.Length - 1; band++)
            {
                int start = boundaries[band];
                int end = boundaries[band + 1];
                int total = 0;
                for (int line = start; line < end; line++)
                    total += counts[line];

                features[offset + band] = total / (double)(samplesPerLine * (end - start));
            }
        }

        private static double GetAspectRatio(PreprocessResult result)
        {
            if (!result.CharacterBounds.HasValue || !IsValidRectangle(result.CharacterBounds.Value))
                throw new ArgumentException("S2 requires valid character bounds in source-image coordinates.", nameof(result));

            Rectangle bounds = result.CharacterBounds.Value;
            if (result.Roi.HasValue)
            {
                Rectangle roi = result.Roi.Value;
                if (!IsValidRectangle(roi) || !roi.Contains(bounds))
                    throw new ArgumentException("The source character bounds must lie within the ROI.", nameof(result));
            }

            return bounds.Width / ((double)bounds.Width + bounds.Height);
        }

        private static bool IsValidRectangle(Rectangle rectangle)
        {
            return rectangle.X >= 0 && rectangle.Y >= 0 && rectangle.Width > 0 && rectangle.Height > 0 &&
                (long)rectangle.X + rectangle.Width <= int.MaxValue &&
                (long)rectangle.Y + rectangle.Height <= int.MaxValue;
        }
    }
}
