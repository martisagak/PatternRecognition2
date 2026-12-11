using System;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms
{
    public partial class MainForm
    {
        private readonly ComboBox sampleClassBox = new ComboBox();
        private readonly ComboBox sampleWriterBox = new ComboBox();
        private readonly Button datasetFolderButton = new Button();
        private readonly Button saveSampleButton = new Button();
        private readonly Button exportFeaturesButton = new Button();
        private readonly Label datasetPathLabel = new Label();
        private readonly Label sampleCountsLabel = new Label();
        private readonly Label datasetStatusLabel = new Label();
        private string datasetRoot;
        private DatasetStore.Inspection datasetInspection;
        private PreprocessResult currentSample;
        private int sampleVersion;
        private bool datasetBusy;

        private static string DatasetPreferencePath => Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "GreekRecognizer", "dataset-location.txt");

        private void InitializeDatasetControls()
        {
            var group = new GroupBox { Text = "Dataset — one handwritten character per sample", Bounds = new Rectangle(10, 629, 500, 110) };
            sampleClassBox.DropDownStyle = ComboBoxStyle.DropDownList;
            sampleWriterBox.DropDownStyle = ComboBoxStyle.DropDownList;
            for (int i = 0; i < StudentNetwork.ClassCount; i++)
                sampleClassBox.Items.Add(DatasetStore.Symbol(i) + "  " + DatasetStore.ClassName(i));
            sampleWriterBox.Items.AddRange(new object[] { "W1", "W2", "W3" });
            sampleClassBox.AccessibleName = "Greek character class";
            sampleWriterBox.AccessibleName = "Writer ID";
            sampleClassBox.Bounds = new Rectangle(8, 15, 147, 23);
            sampleWriterBox.Bounds = new Rectangle(161, 15, 56, 23);
            saveSampleButton.Text = "Save Sample";
            saveSampleButton.Bounds = new Rectangle(223, 14, 105, 24);
            exportFeaturesButton.Text = "Export Features";
            exportFeaturesButton.Bounds = new Rectangle(334, 14, 113, 24);
            datasetFolderButton.Text = "Dataset folder…";
            datasetFolderButton.Bounds = new Rectangle(8, 40, 109, 23);
            datasetPathLabel.Bounds = new Rectangle(123, 44, 368, 16);
            datasetPathLabel.AutoEllipsis = true;
            datasetPathLabel.Text = "No dataset directory selected";
            sampleCountsLabel.Bounds = new Rectangle(8, 64, 483, 27);
            datasetStatusLabel.Bounds = new Rectangle(8, 92, 483, 15);
            datasetStatusLabel.AutoEllipsis = true;
            datasetStatusLabel.Text = "Select a dataset folder, a class, and your writer ID.";
            group.Controls.AddRange(new Control[]
            {
                sampleClassBox, sampleWriterBox, saveSampleButton, exportFeaturesButton,
                datasetFolderButton, datasetPathLabel, sampleCountsLabel, datasetStatusLabel
            });
            Controls.Add(group);

            sampleClassBox.SelectedIndexChanged += (sender, args) => UpdateDatasetControls();
            sampleWriterBox.SelectedIndexChanged += (sender, args) =>
            {
                UpdateDatasetCounts();
                UpdateDatasetControls();
            };
            datasetFolderButton.Click += SelectDatasetFolder;
            saveSampleButton.Click += SaveSample;
            exportFeaturesButton.Click += ExportFeatures;
            Shown += RestoreDatasetFolder;
            UpdateDatasetControls();
        }

        private void InvalidateCurrentSample()
        {
            Interlocked.Increment(ref sampleVersion);
            recognitionVersion++;
            currentSample = null;
            UpdateDatasetControls();
            SetRecognitionFrame(null, null);
        }

        private bool CanSaveCurrentSample()
        {
            return !datasetBusy && datasetRoot != null && sampleClassBox.SelectedIndex >= 0 &&
                sampleWriterBox.SelectedIndex >= 0 && checkBox1.Checked &&
                videoSource != null && videoSource.IsRunning && DatasetStore.CanSave(currentSample);
        }

        private void UpdateDatasetControls()
        {
            saveSampleButton.Enabled = CanSaveCurrentSample();
            datasetFolderButton.Enabled = !datasetBusy;
            exportFeaturesButton.Enabled = !datasetBusy && datasetRoot != null;
        }

        private void UpdateDatasetCounts()
        {
            if (datasetInspection == null)
            {
                sampleCountsLabel.Text = string.Empty;
                return;
            }

            int writer = sampleWriterBox.SelectedIndex;
            int[] classes = Enumerable.Range(0, StudentNetwork.ClassCount).ToArray();
            int Total(int classIndex) => Enumerable.Range(0, 3).Sum(i => datasetInspection.Counts[i, classIndex]);
            string all = "All (" + classes.Sum(Total) + "): " +
                string.Join("  ", classes.Select(i => DatasetStore.Symbol(i) + " " + Total(i)));
            string selected = writer < 0 ? "Select W1, W2, or W3 to see writer counts." :
                sampleWriterBox.Text + " (" + classes.Sum(i => datasetInspection.Counts[writer, i]) + "): " +
                string.Join("  ", classes.Select(i => DatasetStore.Symbol(i) + " " + datasetInspection.Counts[writer, i]));
            sampleCountsLabel.Text = all + Environment.NewLine + selected;
        }

        private async void RestoreDatasetFolder(object sender, EventArgs e)
        {
            try
            {
                string path = File.Exists(DatasetPreferencePath) ? File.ReadAllText(DatasetPreferencePath) : null;
                if (!string.IsNullOrWhiteSpace(path) && Directory.Exists(path))
                    await RunDatasetOperation(path, store => store.Inspect(), "Existing dataset loaded.");
                else if (!string.IsNullOrWhiteSpace(path))
                    datasetStatusLabel.Text = "The previous dataset folder is unavailable. Select it again.";
            }
            catch (Exception error)
            {
                if (!IsDisposed && !Disposing)
                    datasetStatusLabel.Text = "Could not restore the dataset folder: " + error.Message;
            }
        }

        private async void SelectDatasetFolder(object sender, EventArgs e)
        {
            using (var dialog = new FolderBrowserDialog { Description = "Select the dataset root folder", SelectedPath = datasetRoot ?? string.Empty })
            {
                if (dialog.ShowDialog(this) != DialogResult.OK)
                    return;
                if (!await RunDatasetOperation(dialog.SelectedPath, store => store.Inspect(), "Dataset folder selected."))
                    return;
            }

            string selected = datasetRoot;
            try
            {
                await Task.Run(() =>
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(DatasetPreferencePath));
                    File.WriteAllText(DatasetPreferencePath, selected);
                });
            }
            catch (Exception error)
            {
                if (!IsDisposed && !Disposing)
                    datasetStatusLabel.Text = "Folder selected, but it could not be remembered: " + error.Message;
            }
        }

        private async void SaveSample(object sender, EventArgs e)
        {
            if (!CanSaveCurrentSample())
            {
                UpdateDatasetControls();
                return;
            }

            var sample = currentSample;
            var snapshot = new PreprocessResult(sample.Status, sample.Roi, null, sample.CharacterBounds, (byte[])sample.Mask.Clone());
            int classIndex = sampleClassBox.SelectedIndex;
            string writer = (string)sampleWriterBox.SelectedItem;
            InvalidateCurrentSample();
            await RunDatasetOperation(datasetRoot, store => store.Save(snapshot, classIndex, writer),
                "Saved " + DatasetStore.ClassName(classIndex) + " for " + writer + ".");
        }

        private async void ExportFeatures(object sender, EventArgs e)
        {
            if (datasetRoot != null)
                await RunDatasetOperation(datasetRoot, store => store.ExportFeatures(), "Exported features.csv.");
        }

        private async Task<bool> RunDatasetOperation(string path, Func<DatasetStore, DatasetStore.Inspection> operation, string confirmation)
        {
            if (datasetBusy)
                return false;
            datasetBusy = true;
            datasetStatusLabel.Text = "Working with dataset…";
            UpdateDatasetControls();
            try
            {
                var result = await Task.Run(() => operation(new DatasetStore(path)));
                if (IsDisposed || Disposing)
                    return false;

                datasetRoot = path;
                datasetPathLabel.Text = path;
                datasetInspection = result;
                UpdateDatasetCounts();
                datasetStatusLabel.Text = result.Issues.Count == 0 ? confirmation :
                    confirmation + " Warnings: " + result.Issues.Count;
                if (result.Issues.Count != 0)
                    MessageBox.Show(this, string.Join(Environment.NewLine, result.Issues.Take(6)) +
                        (result.Issues.Count > 6 ? Environment.NewLine + "Additional issues: " + (result.Issues.Count - 6) : string.Empty),
                        "Dataset inconsistencies", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return true;
            }
            catch (Exception error)
            {
                if (!IsDisposed && !Disposing)
                {
                    datasetStatusLabel.Text = "Dataset operation failed.";
                    MessageBox.Show(this, error.Message, "Dataset error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
                return false;
            }
            finally
            {
                datasetBusy = false;
                if (!IsDisposed && !Disposing)
                    UpdateDatasetControls();
            }
        }
    }
}
