using System;
using System.Drawing;
using AForge.Imaging;
using AForge.Imaging.Filters;
using AForge.WindowsForms.Preprocessing;
using SMath = System.Math;

namespace AForge.WindowsForms
{
    internal class Settings
    {
        private int _border = 20;
        public int border
        {
            get
            {
                return _border;
            }
            set
            {
                if ((value > 0) && (value < height / 3))
                {
                    _border = value;
                    top = SMath.Max(-_border, SMath.Min(_border, top));
                    left = SMath.Max(-_border, SMath.Min(_border, left));
                }
            }
        }

        public int width = 640;
        public int height = 640;

        /// <summary>
        /// Размер сетки для сенсоров по горизонтали
        /// </summary>
        public int blocksCount = 10;

        /// <summary>
        /// Желаемый размер изображения до обработки
        /// </summary>
        public Size orignalDesiredSize = new Size(500, 500);
        /// <summary>
        /// Желаемый размер изображения после обработки
        /// </summary>
        public Size processedDesiredSize = new Size(500, 500);

        public int margin = 10;
        public int top;
        public int left;

        /// <summary>
        /// Второй этап обработки
        /// </summary>
        public volatile bool processImg = false;

        /// <summary>
        /// Порог при отсечении по цвету
        /// </summary>
        public byte threshold = 120;
        public float differenceLim = 0.15f;

        public void incTop() { if (top < _border) ++top; }
        public void decTop() { if (top > -_border) --top; }
        public void incLeft() { if (left < _border) ++left; }
        public void decLeft() { if (left > -_border) --left; }
    }

    internal class MagicEye
    {
        public Settings settings = new Settings();

        public (Bitmap Original, Bitmap Processed, string Status, PreprocessResult Sample) ProcessImage(Bitmap bitmap, bool normalize)
        {
            if (bitmap == null || bitmap.Width < 3 || bitmap.Height < 3)
                return (null, null, "InvalidInput: The frame is missing or too small.", null);

            var current = settings;
            Rectangle roi = GetCameraRoi(bitmap.Size, current);
            float differenceLimit = current.differenceLim;
            var previewSize = current.orignalDesiredSize;
            int blocks = current.blocksCount;
            var resize = new ResizeBilinear(previewSize.Width, previewSize.Height);
            using (var crop = new Bitmap(roi.Width, roi.Height))
            {
                using (var graphics = Graphics.FromImage(crop))
                    graphics.DrawImage(bitmap, new Rectangle(0, 0, crop.Width, crop.Height), roi, GraphicsUnit.Pixel);

                Bitmap original = resize.Apply(crop);
                try
                {
                    using (var graphics = Graphics.FromImage(original))
                    {
                        int blockWidth = original.Width / blocks;
                        int blockHeight = original.Height / blocks;
                        for (int y = 0; y < blocks; y++)
                            for (int x = 0; x < blocks; x++)
                                graphics.DrawRectangle(Pens.Red, x * blockWidth, y * blockHeight, blockWidth, blockHeight);
                    }

                    if (normalize)
                    {
                        var result = CharacterPreprocessor.Process(bitmap, roi, differenceLimit);
                        return result.Status == PreprocessStatus.Success
                            ? (original, result.CreatePreview(), "Normalized character preview", result)
                            : (original, null, result.Status + ": " + result.Message, null);
                    }

                    using (var source = UnmanagedImage.FromManagedImage(crop))
                    using (var gray = new Grayscale(0.2125, 0.7154, 0.0721).Apply(source))
                    using (var preview = resize.Apply(gray))
                    {
                        new BradleyLocalThresholding { PixelBrightnessDifferenceLimit = differenceLimit }.ApplyInPlace(preview);
                        return (original, preview.ToManagedImage(true), "Thresholded ROI preview", null);
                    }
                }
                catch
                {
                    original.Dispose();
                    throw;
                }
            }
        }

        private static Rectangle GetCameraRoi(Size frame, Settings current)
        {
            int shortSide = SMath.Min(frame.Width, frame.Height);
            double scale = shortSide / 640.0;
            int inset = SMath.Min((shortSide - 3) / 2, (int)SMath.Round(current.border * scale));
            int side = shortSide - 2 * inset;
            int x = (frame.Width - side) / 2 + (int)SMath.Round(current.left * scale);
            int y = (frame.Height - side) / 2 + (int)SMath.Round(current.top * scale);
            x = SMath.Max(0, SMath.Min(frame.Width - side, x));
            y = SMath.Max(0, SMath.Min(frame.Height - side, y));
            return new Rectangle(x, y, side, side);
        }
    }
}
