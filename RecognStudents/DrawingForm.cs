using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Threading.Tasks;
using System.Windows.Forms;
using AForge.WindowsForms.Models;
using AForge.WindowsForms.Preprocessing;
using CanvasPoint = System.Drawing.Point;

namespace AForge.WindowsForms
{
    internal sealed class DrawingForm : Form
    {
        private readonly DrawingCanvas canvas = new DrawingCanvas();
        private readonly NumericUpDown brush = new NumericUpDown { Minimum = 2, Maximum = 18, Value = 6, AccessibleName = "Brush width" };
        private readonly Button clear = new Button { Text = "Clear Canvas" };
        private readonly Button recognize = new Button { Text = "Recognize" };
        private readonly Label status = new Label();
        private readonly TrainedModel model;
        private RecognitionResultView resultView;
        private bool busy;

        private bool HasTrainedModel => model != null && model.CompletedEpochs > 0;
        private string ReadyStatus => HasTrainedModel
            ? "Draw one character, leaving white space around it."
            : "Load or train a model in the main window before recognizing.";

        public DrawingForm(TrainedModel model)
        {
            this.model = model;
            Text = "Draw a Greek Character";
            ClientSize = new Size(480, 552);
            AutoScaleMode = AutoScaleMode.Font;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterParent;
            ShowInTaskbar = false;

            var modelInfo = new Label
            {
                Bounds = new Rectangle(19, 13, 440, 16),
                Text = HasTrainedModel ? RecognitionResultView.DescribeModel(model) : "No trained model loaded"
            };
            canvas.Size = new Size(DrawingCanvas.SizeInPixels, DrawingCanvas.SizeInPixels);
            var frame = new Panel { BorderStyle = BorderStyle.FixedSingle, Bounds = new Rectangle(19, 33, 442, 442) };
            frame.Controls.Add(canvas);
            var brushLabel = new Label { Text = "Brush width (px)", Bounds = new Rectangle(20, 491, 97, 17) };
            brush.Bounds = new Rectangle(119, 486, 58, 24);
            clear.Bounds = new Rectangle(215, 484, 115, 26);
            recognize.Bounds = new Rectangle(340, 484, 120, 26);
            status.Bounds = new Rectangle(20, 519, 440, 30);
            status.Text = ReadyStatus;
            Controls.AddRange(new Control[] { modelInfo, frame, brushLabel, brush, clear, recognize, status });

            brush.ValueChanged += (sender, args) => canvas.BrushWidth = (int)brush.Value;
            canvas.Changed += (sender, args) => InvalidateResult(ReadyStatus);
            clear.Click += (sender, args) => canvas.Clear();
            recognize.Click += async (sender, args) => await RecognizeDrawing();
            UpdateControls();
        }

        private void InvalidateResult(string message)
        {
            status.Text = message;
            resultView?.ClearResult(message);
        }

        private void UpdateControls()
        {
            canvas.Enabled = brush.Enabled = clear.Enabled = !busy;
            recognize.Enabled = !busy && HasTrainedModel;
        }

        private async Task RecognizeDrawing()
        {
            if (busy || !HasTrainedModel)
                return;
            busy = true;
            UpdateControls();
            InvalidateResult("Recognizing drawing…");
            Bitmap snapshot = null;
            try
            {
                snapshot = canvas.Snapshot();
                var outcome = await Task.Run(() =>
                {
                    var sample = CharacterPreprocessor.Process(snapshot);
                    var result = sample.Status == PreprocessStatus.Success ? RecognitionService.Recognize(sample, model) : null;
                    return (Sample: sample, Result: result);
                });
                if (IsDisposed || Disposing)
                    return;
                if (outcome.Result == null)
                {
                    InvalidateResult(outcome.Sample.Status + ": " + outcome.Sample.Message);
                    return;
                }

                if (resultView == null || resultView.IsDisposed)
                    resultView = new RecognitionResultView("Drawing Recognition Result", "Original drawing (snapshot)");
                resultView.SetResult(snapshot, outcome.Sample, model, outcome.Result);
                snapshot = null;
                if (!resultView.Visible)
                    resultView.Show(this);
                else
                    resultView.BringToFront();
                status.Text = $"Recognized {outcome.Result.Symbol} ({outcome.Result.ClassName}).";
            }
            catch (Exception error)
            {
                if (!IsDisposed && !Disposing)
                    InvalidateResult("Recognition failed: " + error.Message);
            }
            finally
            {
                snapshot?.Dispose();
                busy = false;
                if (!IsDisposed && !Disposing)
                    UpdateControls();
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            if (busy)
                e.Cancel = true;
        }

        private sealed class DrawingCanvas : Control
        {
            internal const int SizeInPixels = 440;
            private readonly Bitmap bitmap = new Bitmap(SizeInPixels, SizeInPixels, PixelFormat.Format24bppRgb);
            private bool drawing;
            private CanvasPoint previous;

            internal event EventHandler Changed;
            internal int BrushWidth { get; set; } = 6;

            internal DrawingCanvas()
            {
                AccessibleName = "Drawing canvas";
                BackColor = Color.White;
                Cursor = Cursors.Cross;
                SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
                Clear();
            }

            internal Bitmap Snapshot() => (Bitmap)bitmap.Clone();

            internal void Clear()
            {
                drawing = false;
                Capture = false;
                using (var graphics = Graphics.FromImage(bitmap))
                    graphics.Clear(Color.White);
                Invalidate();
                Changed?.Invoke(this, EventArgs.Empty);
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                base.OnPaint(e);
                e.Graphics.DrawImage(bitmap, ClientRectangle);
            }

            protected override void OnMouseDown(MouseEventArgs e)
            {
                base.OnMouseDown(e);
                if (!Enabled || e.Button != MouseButtons.Left)
                    return;
                drawing = true;
                Capture = true;
                previous = ToBitmapPoint(e.Location);
                DrawTo(previous);
            }

            protected override void OnMouseMove(MouseEventArgs e)
            {
                base.OnMouseMove(e);
                if (drawing)
                    ContinueStroke(e.Location);
            }

            protected override void OnMouseUp(MouseEventArgs e)
            {
                base.OnMouseUp(e);
                if (!drawing || e.Button != MouseButtons.Left)
                    return;
                ContinueStroke(e.Location);
                drawing = false;
                Capture = false;
            }

            protected override void OnMouseCaptureChanged(EventArgs e)
            {
                if (!Capture)
                    drawing = false;
                base.OnMouseCaptureChanged(e);
            }

            private CanvasPoint ToBitmapPoint(CanvasPoint point) => new CanvasPoint(
                (int)System.Math.Floor(point.X * (double)bitmap.Width / ClientSize.Width),
                (int)System.Math.Floor(point.Y * (double)bitmap.Height / ClientSize.Height));

            private void ContinueStroke(CanvasPoint point)
            {
                CanvasPoint next = ToBitmapPoint(point);
                if (next != previous)
                    DrawTo(next);
            }

            private void DrawTo(CanvasPoint next)
            {
                using (var graphics = Graphics.FromImage(bitmap))
                {
                    graphics.SmoothingMode = SmoothingMode.AntiAlias;
                    if (next == previous)
                    {
                        float radius = BrushWidth / 2f;
                        graphics.FillEllipse(Brushes.Black, next.X - radius, next.Y - radius, BrushWidth, BrushWidth);
                    }
                    else
                    {
                        using (var pen = new Pen(Color.Black, BrushWidth) { StartCap = LineCap.Round, EndCap = LineCap.Round })
                            graphics.DrawLine(pen, previous, next);
                    }
                }
                previous = next;
                Invalidate();
                Changed?.Invoke(this, EventArgs.Empty);
            }

            protected override void Dispose(bool disposing)
            {
                if (disposing)
                    bitmap.Dispose();
                base.Dispose(disposing);
            }
        }
    }
}
