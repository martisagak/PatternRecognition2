using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Data;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using AForge.Video;
using AForge.Video.DirectShow;
using System.Diagnostics;
using System.IO.Ports;
using System.Threading;
using AForge.WindowsForms.Preprocessing;
using AForge.WindowsForms.Models;

namespace AForge.WindowsForms
{
    delegate bool FormUpdateDelegate(Bitmap original, Bitmap processed, string status, TimeSpan elapsed, Func<bool> isCurrent,
        PreprocessResult sample, Bitmap recognitionFrame);

    public partial class MainForm : Form
    {
        /// <summary>
        /// Класс, реализующий всю логику работы
        /// </summary>
        private Controller controller = null;
        private TrainedModel activeModel;
        private readonly Button drawingButton = new Button { Text = "Drawing…", Bounds = new Rectangle(238, 565, 125, 25) };

        /// <summary>
        /// Список устройств для снятия видео (веб-камер)
        /// </summary>
        private FilterInfoCollection videoDevicesList;
        private VideoCapabilities[] videoModes = new VideoCapabilities[0];
        
        /// <summary>
        /// Выбранное устройство для видео
        /// </summary>
        private IVideoSource videoSource;
        
        /// <summary>
        /// Таймер для обновления объектов интерфейса
        /// </summary>
        System.Threading.Timer updateTmr;

        private bool UpdateFormFields(Bitmap original, Bitmap processed, string status, TimeSpan elapsed, Func<bool> isCurrent,
            PreprocessResult sample, Bitmap recognitionFrame)
        {
            if (!IsHandleCreated || IsDisposed || Disposing)
                return false;

            if (InvokeRequired)
            {
                try
                {
                    return (bool)Invoke(new FormUpdateDelegate(UpdateFormFields), original, processed, status, elapsed, isCurrent, sample, recognitionFrame);
                }
                catch (InvalidOperationException) when (!IsHandleCreated || IsDisposed || Disposing)
                {
                    return false;
                }
            }

            if (!isCurrent())
                return false;

            ticksLabel.Text = "Тики : " + elapsed;
            statusLabel.Text = "Status: " + status;
            ReplacePreview(originalImageBox, original);
            ReplacePreview(processedImgBox, processed);
            currentSample = sample;
            UpdateDatasetControls();
            SetRecognitionFrame(recognitionFrame, status);
            return true;
        }

        private static void ReplacePreview(PictureBox pictureBox, Bitmap image)
        {
            Image previous = pictureBox.Image;
            pictureBox.Image = image;
            previous?.Dispose();
        }

        public MainForm()
        {
            InitializeComponent();
            // Список камер получаем
            controller = new Controller(new FormUpdateDelegate(UpdateFormFields));
            InitializeDatasetControls();
            var modelsButton = new Button { Text = "Models / Training", Bounds = new Rectangle(376, 601, 125, 25) };
            modelsButton.Click += OpenTrainingForm;
            Controls.Add(modelsButton);
            drawingButton.Click += OpenDrawingForm;
            Controls.Add(drawingButton);
            InitializeRecognitionControls(modelsButton);
            borderTrackBar.Value = controller.settings.border;
            StartButton.Enabled = false;
            try
            {
                videoDevicesList = new FilterInfoCollection(FilterCategory.VideoInputDevice);
            }
            catch (Exception ex)
            {
                ShowCameraError("Could not list webcams: " + ex.Message);
                return;
            }
            foreach (FilterInfo videoDevice in videoDevicesList)
            {
                cmbVideoSource.Items.Add(videoDevice.Name);
            }
            if (cmbVideoSource.Items.Count > 0)
            {
                cmbVideoSource.SelectedIndex = 0;
                LoadVideoResolutions();
            }
            else
            {
                ShowCameraError("No webcam is available.");
            }
        }

        private void video_NewFrame(object sender, NewFrameEventArgs eventArgs)
        {
            if (!controller.Ready)
                return;

            int version = Volatile.Read(ref sampleVersion);
            bool normalize = controller.settings.processImg;
            _ = controller.ProcessImage((Bitmap)eventArgs.Frame.Clone(), normalize,
                () => ReferenceEquals(videoSource, sender) && checkBox1.Checked == normalize &&
                    Volatile.Read(ref sampleVersion) == version);
        }

        private void btnStart_Click(object sender, EventArgs e)
        {
            if (videoSource != null)
            {
                StopCapture();
                return;
            }

            int cameraIndex = cmbVideoSource.SelectedIndex;
            int modeIndex = resolutionsBox.SelectedIndex;
            if (videoDevicesList == null || cameraIndex < 0 || cameraIndex >= videoDevicesList.Count)
            {
                ShowCameraError("Select an available webcam.");
                return;
            }
            if (modeIndex < 0 || modeIndex >= videoModes.Length)
            {
                ShowCameraError("Select a supported webcam resolution.");
                return;
            }

            VideoCaptureDevice device = null;
            InvalidateCurrentSample();
            try
            {
                device = new VideoCaptureDevice(videoDevicesList[cameraIndex].MonikerString);
                device.VideoResolution = videoModes[modeIndex];
                device.NewFrame += video_NewFrame;
                device.VideoSourceError += video_VideoSourceError;
                device.PlayingFinished += video_PlayingFinished;
                device.Start();
            }
            catch (Exception ex)
            {
                if (device != null)
                {
                    device.NewFrame -= video_NewFrame;
                    device.VideoSourceError -= video_VideoSourceError;
                    device.PlayingFinished -= video_PlayingFinished;
                }
                ShowCameraError("Could not start webcam capture: " + ex.Message);
                return;
            }

            videoSource = device;
            UpdateDatasetControls();
            UpdateRecognitionControls();
            StartButton.Text = "Стоп";
            controlPanel.Enabled = true;
            cmbVideoSource.Enabled = false;
        }

        private void OpenTrainingForm(object sender, EventArgs e)
        {
            using (var training = new TrainingForm(datasetRoot, activeModel))
            {
                training.ShowDialog(this);
                if (!ReferenceEquals(activeModel, training.ActiveModel))
                    SetRecognitionModel(training.ActiveModel);
            }
        }

        private void OpenDrawingForm(object sender, EventArgs e)
        {
            if (recognitionBusy)
                return;
            using (var drawing = new DrawingForm(activeModel))
                drawing.ShowDialog(this);
        }

        private void StopCapture()
        {
            videoSource.NewFrame -= video_NewFrame;
            videoSource.VideoSourceError -= video_VideoSourceError;
            videoSource.PlayingFinished -= video_PlayingFinished;
            videoSource.SignalToStop();
            videoSource = null;
            InvalidateCurrentSample();
            ClearCameraPreviews();
            StartButton.Text = "Старт";
            controlPanel.Enabled = false;
            cmbVideoSource.Enabled = true;
        }

        private void video_PlayingFinished(object sender, ReasonToFinishPlaying reason)
        {
            if (!IsHandleCreated || IsDisposed || Disposing)
                return;

            try
            {
                BeginInvoke((Action)(() =>
                {
                    if (ReferenceEquals(videoSource, sender))
                    {
                        InvalidateCurrentSample();
                        ClearCameraPreviews();
                    }
                }));
            }
            catch (InvalidOperationException) when (!IsHandleCreated || IsDisposed || Disposing)
            {
            }
        }

        private void video_VideoSourceError(object sender, VideoSourceErrorEventArgs e)
        {
            if (!IsHandleCreated || IsDisposed)
                return;

            try
            {
                BeginInvoke((Action)(() =>
                {
                    if (videoSource != sender)
                        return;

                    StopCapture();
                    ShowCameraError("Webcam capture failed: " + e.Description);
                }));
            }
            catch (InvalidOperationException)
            {
            }
        }

        private void ShowCameraError(string message)
        {
            MessageBox.Show(message, "Camera error", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }

        private void tresholdTrackBar_ValueChanged(object sender, EventArgs e)
        {
            controller.settings.threshold = (byte)tresholdTrackBar.Value;
            controller.settings.differenceLim = (float)tresholdTrackBar.Value/tresholdTrackBar.Maximum;
        }

        private void borderTrackBar_ValueChanged(object sender, EventArgs e)
        {
            controller.settings.border = borderTrackBar.Value;
        }

        private void marginTrackBar_ValueChanged(object sender, EventArgs e)
        {
            controller.settings.margin = marginTrackBar.Value;
        }

        private void MainForm_FormClosing(object sender, FormClosingEventArgs e)
        {
            if (updateTmr != null)
                updateTmr.Dispose();

            if (videoSource != null)
                StopCapture();
            ClearCameraPreviews();
        }

        private void ClearCameraPreviews()
        {
            ReplacePreview(originalImageBox, null);
            ReplacePreview(processedImgBox, null);
        }

        private void MainForm_KeyDown(object sender, KeyEventArgs e)
        {
            switch(e.KeyCode)
            {
                case Keys.W: controller.settings.decTop(); Debug.WriteLine("Up!"); break;
                case Keys.S: controller.settings.incTop(); Debug.WriteLine("Down!"); break;
                case Keys.A: controller.settings.decLeft(); Debug.WriteLine("Left!"); break;
                case Keys.D: controller.settings.incLeft(); Debug.WriteLine("Right!"); break;
                case Keys.Q: controller.settings.border++; Debug.WriteLine("Plus!"); break;
                case Keys.E: controller.settings.border--; Debug.WriteLine("Minus!"); break;
            }
        }

        private void cmbVideoSource_SelectionChangeCommitted(object sender, EventArgs e)
        {
            LoadVideoResolutions();
        }

        private void LoadVideoResolutions()
        {
            resolutionsBox.Items.Clear();
            videoModes = new VideoCapabilities[0];
            StartButton.Enabled = false;

            int cameraIndex = cmbVideoSource.SelectedIndex;
            if (videoDevicesList == null || cameraIndex < 0 || cameraIndex >= videoDevicesList.Count)
                return;

            try
            {
                var device = new VideoCaptureDevice(videoDevicesList[cameraIndex].MonikerString);
                videoModes = device.VideoCapabilities;
            }
            catch (Exception ex)
            {
                ShowCameraError("Could not initialize the selected webcam: " + ex.Message);
                return;
            }

            if (videoModes.Length == 0)
            {
                ShowCameraError("The selected webcam does not report any supported resolutions.");
                return;
            }

            foreach (VideoCapabilities mode in videoModes)
                resolutionsBox.Items.Add(mode.FrameSize.ToString());
            resolutionsBox.SelectedIndex = 0;
            StartButton.Enabled = true;
        }

        private void checkBox1_CheckedChanged(object sender, EventArgs e)
        {
            controller.settings.processImg = checkBox1.Checked;
            InvalidateCurrentSample();
            ReplacePreview(processedImgBox, null);
            statusLabel.Text = "Status: Waiting for a frame";
        }
    }
}
