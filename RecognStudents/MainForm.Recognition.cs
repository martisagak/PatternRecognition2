using System;
using System.Drawing;
using System.Threading.Tasks;
using System.Windows.Forms;
using AForge.WindowsForms.Models;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms
{
    public partial class MainForm
    {
        private readonly Button loadRecognitionModel = new Button { Text = "Load Model…", Bounds = new Rectangle(8, 17, 100, 24) };
        private readonly Label recognitionModelLabel = new Label { Bounds = new Rectangle(8, 44, 259, 16) };
        private readonly Label recognitionStatusLabel = new Label { Bounds = new Rectangle(8, 61, 259, 28), AutoEllipsis = true };
        private Button trainingLauncher;
        private Bitmap recognitionFrame;
        private RecognitionResultView recognitionView;
        private int recognitionVersion;
        private bool recognitionBusy;
        private string frameRejection;
        private string recognitionNotice;

        private void InitializeRecognitionControls(Button modelsButton)
        {
            trainingLauncher = modelsButton;
            var group = new GroupBox { Text = "Webcam Recognition", Bounds = new Rectangle(158, 109, 276, 91) };
            ProcessButton.Text = "Recognize";
            ProcessButton.Anchor = AnchorStyles.Top | AnchorStyles.Left;
            ProcessButton.Bounds = new Rectangle(113, 17, 102, 24);
            ProcessButton.Click += async (sender, args) => await RecognizeCurrentFrame();
            loadRecognitionModel.Click += SelectRecognitionModel;
            checkBox1.Text = "Process";
            group.Controls.AddRange(new Control[] { loadRecognitionModel, ProcessButton, recognitionModelLabel, recognitionStatusLabel });
            panel2.Controls.Add(group);
            Disposed += (sender, args) =>
            {
                recognitionFrame?.Dispose();
                recognitionFrame = null;
            };
            UpdateRecognitionControls();
        }

        private void SetRecognitionFrame(Bitmap frame, string status)
        {
            recognitionFrame?.Dispose();
            recognitionFrame = frame;
            frameRejection = frame == null ? status : null;
            if (frame == null)
            {
                recognitionVersion++;
                recognitionNotice = null;
                recognitionView?.ClearResult(RecognitionBlocker());
            }
            UpdateRecognitionControls();
        }

        private void SetRecognitionModel(TrainedModel model)
        {
            activeModel = model;
            recognitionVersion++;
            recognitionView?.ClearResult("Model changed. Recognize another snapshot.");
            UpdateRecognitionControls();
        }

        private string RecognitionBlocker()
        {
            if (videoSource == null || !videoSource.IsRunning)
                return "Start the webcam to recognize.";
            if (!checkBox1.Checked)
                return "Enable Process to normalize a character.";
            if (recognitionFrame == null || currentSample?.Status != PreprocessStatus.Success)
                return frameRejection ?? "Waiting for a valid character.";
            if (activeModel == null)
                return "Load or train a model first.";
            return null;
        }

        private void UpdateRecognitionControls()
        {
            if (trainingLauncher == null)
                return;
            string blocker = RecognitionBlocker();
            ProcessButton.Enabled = !recognitionBusy && blocker == null;
            loadRecognitionModel.Enabled = trainingLauncher.Enabled = drawingButton.Enabled = !recognitionBusy;
            recognitionModelLabel.Text = activeModel == null ? "No model loaded" : RecognitionResultView.DescribeModel(activeModel);
            recognitionStatusLabel.Text = recognitionNotice ?? blocker ?? "Ready to recognize the current character.";
        }

        private async void SelectRecognitionModel(object sender, EventArgs args)
        {
            using (var dialog = new OpenFileDialog { Filter = "Greek model (*.xml)|*.xml" })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    await LoadRecognitionModel(dialog.FileName);
        }

        private async Task LoadRecognitionModel(string path)
        {
            if (recognitionBusy)
                return;
            recognitionBusy = true;
            recognitionNotice = "Loading model…";
            UpdateRecognitionControls();
            try
            {
                var model = await Task.Run(() => ModelStore.Load(path));
                if (!IsDisposed && !Disposing)
                    SetRecognitionModel(model);
            }
            catch (Exception error)
            {
                if (!IsDisposed && !Disposing)
                    MessageBox.Show(this, error.Message, "Model load failed", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                recognitionBusy = false;
                recognitionNotice = null;
                if (!IsDisposed && !Disposing)
                    UpdateRecognitionControls();
            }
        }

        private async Task RecognizeCurrentFrame()
        {
            if (recognitionBusy || RecognitionBlocker() != null)
                return;

            var model = activeModel;
            var source = videoSource;
            int version = recognitionVersion;
            bool IsCurrent() => !IsDisposed && !Disposing && version == recognitionVersion &&
                ReferenceEquals(source, videoSource) && source.IsRunning && checkBox1.Checked;

            Bitmap frame = null;
            recognitionBusy = true;
            recognitionNotice = "Recognizing snapshot…";
            UpdateRecognitionControls();
            try
            {
                var sample = currentSample;
                var snapshot = new PreprocessResult(sample.Status, sample.Roi, sample.Message,
                    sample.CharacterBounds, (byte[])sample.Mask.Clone());
                frame = (Bitmap)recognitionFrame.Clone();
                var result = await Task.Run(() => RecognitionService.Recognize(snapshot, model));
                if (!IsCurrent())
                    return;

                if (recognitionView == null || recognitionView.IsDisposed)
                    recognitionView = new RecognitionResultView();
                recognitionView.SetResult(frame, snapshot, model, result);
                frame = null;
                if (!recognitionView.Visible)
                    recognitionView.Show(this);
                else
                    recognitionView.BringToFront();
            }
            catch (Exception error)
            {
                if (IsCurrent())
                {
                    recognitionView?.ClearResult("Recognition failed.");
                    MessageBox.Show(this, error.Message, "Recognition failed", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
            finally
            {
                frame?.Dispose();
                recognitionBusy = false;
                recognitionNotice = null;
                if (!IsDisposed && !Disposing)
                    UpdateRecognitionControls();
            }
        }
    }
}
