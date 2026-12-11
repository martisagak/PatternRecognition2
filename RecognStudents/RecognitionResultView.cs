using System;
using System.Drawing;
using System.Globalization;
using System.Linq;
using System.Windows.Forms;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Models;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms
{
    internal sealed class RecognitionResultView : Form
    {
        private readonly PictureBox input;
        private readonly PictureBox normalized = CreatePreviewBox("Normalized 100 × 100 mask");
        private readonly Label summary = new Label { Dock = DockStyle.Fill };
        private readonly Label geometry = new Label { Dock = DockStyle.Fill };
        private readonly Label featureHeading = new Label { Dock = DockStyle.Fill };
        private readonly TextBox features = new TextBox
        {
            Dock = DockStyle.Fill, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both, WordWrap = false
        };
        private readonly ListView scores = new ListView
        {
            Dock = DockStyle.Fill, View = View.Details, FullRowSelect = true, HeaderStyle = ColumnHeaderStyle.Nonclickable,
            AccessibleName = "Activation scores in class order"
        };

        public RecognitionResultView() : this("Webcam Recognition Result", "Full webcam frame (snapshot)")
        {
        }

        public RecognitionResultView(string title, string inputLabel)
        {
            input = CreatePreviewBox(inputLabel);
            Text = title;
            ClientSize = new Size(850, 495);
            MinimumSize = new Size(710, 445);
            StartPosition = FormStartPosition.CenterParent;
            ShowInTaskbar = false;
            AutoScaleMode = AutoScaleMode.Font;

            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 3, RowCount = 5, Padding = new Padding(8) };
            foreach (float width in new[] { 34f, 30f, 36f })
                layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, width));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 41));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 65));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 32));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 20));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 35));
            layout.Controls.Add(summary, 0, 0);
            layout.SetColumnSpan(summary, 3);
            layout.Controls.Add(PreviewGroup(inputLabel, input), 0, 1);
            layout.Controls.Add(PreviewGroup("Normalized 100 × 100 mask", normalized), 1, 1);
            layout.Controls.Add(scores, 2, 1);
            layout.Controls.Add(geometry, 0, 2);
            layout.SetColumnSpan(geometry, 3);
            layout.Controls.Add(featureHeading, 0, 3);
            layout.SetColumnSpan(featureHeading, 3);
            layout.Controls.Add(features, 0, 4);
            layout.SetColumnSpan(features, 3);
            Controls.Add(layout);

            scores.Columns.Add("Class", 118);
            scores.Columns.Add("Activation", 108);
        }

        internal static string DescribeModel(TrainedModel model)
        {
            string backend = model.Implementation == NetworkImplementation.Custom ? "StudentNetwork" : "AForge";
            return $"{backend} / {model.Configuration} / {model.InputSize} → {TrainedModel.HiddenSize} → {StudentNetwork.ClassCount}";
        }

        private static PictureBox CreatePreviewBox(string name) => new PictureBox
        {
            Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, AccessibleName = name
        };

        private static GroupBox PreviewGroup(string text, PictureBox preview)
        {
            var group = new GroupBox { Dock = DockStyle.Fill, Text = text };
            group.Controls.Add(preview);
            return group;
        }

        public void SetResult(Bitmap frame, PreprocessResult sample, TrainedModel model, RecognitionService.Result result)
        {
            summary.Text = $"Prediction: {result.Symbol}  {result.ClassIndex} — {result.ClassName}    " +
                $"Network prediction: {result.PredictionDuration.TotalMilliseconds:F3} ms" + Environment.NewLine +
                DescribeModel(model) + $"    Input dimension: {model.InputSize}";
            geometry.Text = $"Input: {frame.Width} × {frame.Height}    ROI: {sample.Roi}    Character bounds: {sample.CharacterBounds}";
            featureHeading.Text = $"{model.Configuration} features ({result.Features.Length}, zero-based order)";
            features.Lines = Enumerable.Range(0, (result.Features.Length + 2) / 3).Select(row =>
                string.Join("    ", Enumerable.Range(row * 3, System.Math.Min(3, result.Features.Length - row * 3))
                    .Select(index => $"[{index:D2}] {FormatValue(result.Features[index])}"))).ToArray();

            scores.BeginUpdate();
            try
            {
                scores.Items.Clear();
                for (int i = 0; i < result.Scores.Length; i++)
                {
                    bool predicted = i == result.ClassIndex;
                    var item = new ListViewItem($"{(predicted ? "★ " : "")}{i} {DatasetStore.Symbol(i)} {DatasetStore.ClassName(i)}");
                    item.SubItems.Add(FormatValue(result.Scores[i]));
                    if (predicted)
                        item.BackColor = Color.LightGoldenrodYellow;
                    scores.Items.Add(item);
                }
            }
            finally
            {
                scores.EndUpdate();
            }

            scores.Columns[1].Width = 160;
            ReplaceImage(normalized, sample.CreatePreview());
            ReplaceImage(input, frame);
        }

        private static string FormatValue(double value) => value.ToString("G17", CultureInfo.InvariantCulture);

        public void ClearResult(string reason)
        {
            if (IsDisposed || Disposing)
                return;
            summary.Text = reason;
            geometry.Text = featureHeading.Text = features.Text = string.Empty;
            scores.Items.Clear();
            ReplaceImage(input, null);
            ReplaceImage(normalized, null);
        }

        private static void ReplaceImage(PictureBox preview, Image image)
        {
            var previous = preview.Image;
            preview.Image = image;
            previous?.Dispose();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                ReplaceImage(input, null);
                ReplaceImage(normalized, null);
            }
            base.Dispose(disposing);
        }
    }
}
