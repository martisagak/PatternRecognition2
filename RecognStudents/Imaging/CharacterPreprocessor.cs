using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using AForge.Imaging;
using AForge.Imaging.Filters;
using SMath = System.Math;

namespace AForge.WindowsForms.Preprocessing
{
    public enum PreprocessStatus
    {
        Success,
        InvalidInput,
        InvalidRoi,
        Empty,
        DarkBackground,
        LowContrast,
        NoiseOnly,
        Clipped
    }

    public sealed class PreprocessResult
    {
        public PreprocessStatus Status { get; }
        public Rectangle? Roi { get; }
        public Rectangle? CharacterBounds { get; }
        public byte[] Mask { get; }
        public string Message { get; }

        internal PreprocessResult(PreprocessStatus status, Rectangle? roi, string message,
            Rectangle? characterBounds = null, byte[] mask = null)
        {
            Status = status;
            Roi = roi;
            CharacterBounds = characterBounds;
            Mask = mask;
            Message = message;
        }

        public Bitmap CreatePreview()
        {
            if (Mask == null)
                return null;

            int size = CharacterPreprocessor.CanvasSize;
            using (var image = UnmanagedImage.Create(size, size, PixelFormat.Format8bppIndexed))
            {
                var row = new byte[size];
                for (int y = 0; y < size; y++)
                {
                    for (int x = 0; x < size; x++)
                        row[x] = Mask[y * size + x] == 0 ? (byte)255 : (byte)0;
                    Marshal.Copy(row, 0, IntPtr.Add(image.ImageData, y * image.Stride), size);
                }
                return image.ToManagedImage(true);
            }
        }
    }

    public static class CharacterPreprocessor
    {
        public const int CanvasSize = 100;
        private const int ContentSize = 90;
        private const int MinimumDimension = 3;
        private const int DarkLevel = 64;
        private const int MinimumContrast = 12;
        private const int SpeckArea = 2;
        private const int SpeckProximity = 3;

        public static PreprocessResult Process(Bitmap bitmap, Rectangle? roi = null, float brightnessDifferenceLimit = 0.15f)
        {
            if (bitmap == null)
                return new PreprocessResult(PreprocessStatus.InvalidInput, null, "No input bitmap was supplied.");

            int width;
            int height;
            try
            {
                width = bitmap.Width;
                height = bitmap.Height;
            }
            catch (ArgumentException)
            {
                return new PreprocessResult(PreprocessStatus.InvalidInput, null, "The input bitmap could not be read.");
            }

            if (width < MinimumDimension || height < MinimumDimension)
                return new PreprocessResult(PreprocessStatus.InvalidInput, null, "The input bitmap is too small.");

            Rectangle region = roi ?? new Rectangle(0, 0, width, height);
            if (region.Width < MinimumDimension || region.Height < MinimumDimension ||
                region.X < 0 || region.Y < 0 || region.X > width - region.Width || region.Y > height - region.Height)
                return new PreprocessResult(PreprocessStatus.InvalidRoi, null, "The ROI is too small or lies outside the input bitmap.");

            if ((long)region.Width * region.Height > int.MaxValue / 4)
                return new PreprocessResult(PreprocessStatus.InvalidInput, region, "The selected image is too large to process.");

            if (float.IsNaN(brightnessDifferenceLimit) || brightnessDifferenceLimit < 0 || brightnessDifferenceLimit > 1)
                return new PreprocessResult(PreprocessStatus.InvalidInput, region, "The Bradley brightness difference limit must be between 0 and 1.");

            UnmanagedImage gray;
            try
            {
                gray = ExtractGrayscale(bitmap, region);
            }
            catch (ArgumentException)
            {
                return new PreprocessResult(PreprocessStatus.InvalidInput, region, "The selected bitmap region could not be read.");
            }
            catch (ExternalException)
            {
                return new PreprocessResult(PreprocessStatus.InvalidInput, region, "The selected bitmap region could not be converted.");
            }

            using (gray)
            {
                PreprocessResult rejected = CheckTone(gray, region);
                if (rejected != null)
                    return rejected;

                int window = SMath.Max(15, (int)SMath.Round(41.0 * SMath.Max(gray.Width, gray.Height) / 500)) | 1;
                int maxWindow = SMath.Min(gray.Width, gray.Height);
                new BradleyLocalThresholding
                {
                    WindowSize = SMath.Min(window, maxWindow - (1 - maxWindow % 2)),
                    PixelBrightnessDifferenceLimit = brightnessDifferenceLimit
                }.ApplyInPlace(gray);
                new Invert().ApplyInPlace(gray);
                return NormalizeForeground(gray, region);
            }
        }

        private static UnmanagedImage ExtractGrayscale(Bitmap bitmap, Rectangle region)
        {
            using (var crop = new Bitmap(region.Width, region.Height, PixelFormat.Format24bppRgb))
            {
                using (Graphics graphics = Graphics.FromImage(crop))
                {
                    graphics.Clear(Color.White);
                    graphics.DrawImage(bitmap, new Rectangle(0, 0, crop.Width, crop.Height), region, GraphicsUnit.Pixel);
                }
                using (var color = UnmanagedImage.FromManagedImage(crop))
                    return new Grayscale(0.2125, 0.7154, 0.0721).Apply(color);
            }
        }

        private static PreprocessResult CheckTone(UnmanagedImage gray, Rectangle region)
        {
            var row = new byte[gray.Width];
            int minimum = 255;
            int maximum = 0;
            long borderSum = 0;
            int borderCount = 0;
            for (int y = 0; y < gray.Height; y++)
            {
                Marshal.Copy(IntPtr.Add(gray.ImageData, y * gray.Stride), row, 0, row.Length);
                for (int x = 0; x < row.Length; x++)
                {
                    int value = row[x];
                    minimum = SMath.Min(minimum, value);
                    maximum = SMath.Max(maximum, value);
                    if (y == 0 || y == gray.Height - 1 || x == 0 || x == row.Length - 1)
                    {
                        borderSum += value;
                        borderCount++;
                    }
                }
            }

            if (maximum < DarkLevel || borderSum < (long)DarkLevel * borderCount)
                return new PreprocessResult(PreprocessStatus.DarkBackground, region, "Use dark ink on well-lit white paper.");
            if (minimum >= 240)
                return new PreprocessResult(PreprocessStatus.Empty, region, "No visible ink was found.");
            if (maximum - minimum < MinimumContrast)
                return new PreprocessResult(PreprocessStatus.LowContrast, region, "There is not enough contrast to isolate a character.");
            return null;
        }

        private static PreprocessResult NormalizeForeground(UnmanagedImage foreground, Rectangle region)
        {
            var counter = new BlobCounter();
            counter.ProcessImage(foreground);
            Blob[] components = counter.GetObjectsInformation();
            if (components.Length == 0)
                return new PreprocessResult(PreprocessStatus.Empty, region, "No foreground was detected after thresholding.");

            int[] labels = counter.ObjectLabels;
            var substantial = new bool[components.Length + 1];
            var accepted = new bool[substantial.Length];
            foreach (Blob component in components)
                substantial[component.ID] = component.Area > SpeckArea;

            Rectangle bounds = Rectangle.Empty;
            foreach (Blob component in components)
            {
                Rectangle box = component.Rectangle;
                if (!substantial[component.ID] && !NearSubstantialInk(box, labels, substantial, foreground.Width, foreground.Height))
                    continue;

                accepted[component.ID] = true;
                bounds = bounds.IsEmpty ? box : Rectangle.Union(bounds, box);
            }

            if (bounds.IsEmpty)
                return new PreprocessResult(PreprocessStatus.NoiseOnly, region, "Only isolated specks were detected.");

            var sourceBounds = bounds;
            sourceBounds.Offset(region.X, region.Y);
            if (bounds.Left == 0 || bounds.Top == 0 || bounds.Right == foreground.Width || bounds.Bottom == foreground.Height)
                return new PreprocessResult(PreprocessStatus.Clipped, region, "Keep the whole character inside the ROI.", sourceBounds);

            byte[] mask = ResizeAndCenter(labels, accepted, foreground.Width, bounds);
            return new PreprocessResult(PreprocessStatus.Success, region, null, sourceBounds, mask);
        }

        private static bool NearSubstantialInk(Rectangle box, int[] labels, bool[] substantial, int width, int height)
        {
            box.Inflate(SpeckProximity, SpeckProximity);
            box.Intersect(new Rectangle(0, 0, width, height));
            for (int y = box.Top; y < box.Bottom; y++)
                for (int x = box.Left; x < box.Right; x++)
                    if (substantial[labels[y * width + x]])
                        return true;
            return false;
        }

        private static byte[] ResizeAndCenter(int[] labels, bool[] accepted, int sourceWidth, Rectangle bounds)
        {
            double scale = SMath.Min((double)ContentSize / bounds.Width, (double)ContentSize / bounds.Height);
            int width = SMath.Max(1, (int)SMath.Round(bounds.Width * scale, MidpointRounding.AwayFromZero));
            int height = SMath.Max(1, (int)SMath.Round(bounds.Height * scale, MidpointRounding.AwayFromZero));
            int left = (CanvasSize - width) / 2;
            int top = (CanvasSize - height) / 2;
            var mask = new byte[CanvasSize * CanvasSize];
            var represented = new bool[accepted.Length];
            double stepX = (double)bounds.Width / width;
            double stepY = (double)bounds.Height / height;

            using (var crop = UnmanagedImage.Create(bounds.Width, bounds.Height, PixelFormat.Format8bppIndexed))
            {
                var row = new byte[bounds.Width];
                for (int y = 0; y < bounds.Height; y++)
                {
                    int source = (bounds.Top + y) * sourceWidth + bounds.Left;
                    for (int x = 0; x < row.Length; x++)
                        row[x] = accepted[labels[source + x]] ? (byte)255 : (byte)0;
                    Marshal.Copy(row, 0, IntPtr.Add(crop.ImageData, y * crop.Stride), row.Length);
                }

                using (var resized = new ResizeNearestNeighbor(width, height).Apply(crop))
                {
                    var scaledRow = new byte[width];
                    for (int y = 0; y < height; y++)
                    {
                        Marshal.Copy(IntPtr.Add(resized.ImageData, y * resized.Stride), scaledRow, 0, width);
                        int source = (bounds.Top + (int)(y * stepY)) * sourceWidth + bounds.Left;
                        for (int x = 0; x < width; x++)
                        {
                            if (scaledRow[x] == 0)
                                continue;
                            mask[(top + y) * CanvasSize + left + x] = 1;
                            represented[labels[source + (int)(x * stepX)]] = true;
                        }
                    }
                }
            }

            for (int label = 1; label < accepted.Length; label++)
            {
                if (!accepted[label] || represented[label])
                    continue;
                RestoreUnsampledComponents(mask, labels, accepted, represented, sourceWidth, bounds, width, height, left, top);
                break;
            }
            return mask;
        }

        private static void RestoreUnsampledComponents(byte[] mask, int[] labels, bool[] accepted, bool[] represented,
            int sourceWidth, Rectangle bounds, int width, int height, int left, int top)
        {
            for (int y = 0; y < bounds.Height; y++)
            {
                int destination = (top + (int)((long)y * height / bounds.Height)) * CanvasSize + left;
                int source = (bounds.Top + y) * sourceWidth + bounds.Left;
                for (int x = 0; x < bounds.Width; x++)
                {
                    int label = labels[source + x];
                    if (accepted[label] && !represented[label])
                        mask[destination + (int)((long)x * width / bounds.Width)] = 1;
                }
            }
        }
    }
}
