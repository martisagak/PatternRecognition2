using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using AForge.WindowsForms.Dataset;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms.Models
{
    internal sealed class TrainingForm : Form
    {
        private readonly TextBox folderPath = new TextBox { ReadOnly = true, Dock = DockStyle.Fill, AccessibleName = "Dataset directory" };
        private readonly ComboBox backend = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = 130, AccessibleName = "Network backend" };
        private readonly ComboBox sensor = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = 65, AccessibleName = "Sensor configuration" };
        private readonly NumericUpDown epochs = new NumericUpDown { Minimum = 1, Maximum = 10000, Value = ModelTrainer.DefaultEpochCount, Width = 75, AccessibleName = "Epochs" };
        private readonly NumericUpDown seed = new NumericUpDown { Minimum = int.MinValue, Maximum = int.MaxValue, Value = ModelTrainer.DefaultSeed, Width = 100, AccessibleName = "Random seed" };
        private readonly Button browse = MakeButton("Dataset folder…");
        private readonly Button train = MakeButton("Train Final Model");
        private readonly Button evaluate = MakeButton("Evaluate 80/20");
        private readonly Button cancel = MakeButton("Cancel");
        private readonly Button save = MakeButton("Save Model…");
        private readonly Button load = MakeButton("Load Model…");
        private readonly Button clear = MakeButton("Clear Comparison");
        private readonly ProgressBar progressBar = new ProgressBar { Dock = DockStyle.Fill, Maximum = 100, AccessibleName = "Training progress" };
        private readonly Label progressLabel = MakeLabel("Epoch: —    Training loss: —    Elapsed: —");
        private readonly Label status = MakeLabel("Select a dataset. Evaluation does not replace the active model.");
        private readonly Label activeLabel = MakeLabel(string.Empty);
        private readonly Label comparisonLabel = MakeLabel("Held-out comparison. Clear it to reload the dataset.");
        private readonly DataGridView table = new DataGridView
        {
            Dock = DockStyle.Fill, ReadOnly = true, AllowUserToAddRows = false, AllowUserToDeleteRows = false,
            RowHeadersVisible = false, AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill,
            AccessibleName = "Held-out comparison"
        };
        private IReadOnlyList<(string SampleId, string WriterId, int ClassIndex, PreprocessResult Result)> comparisonSamples;
        private ModelTrainer.DatasetSplit comparisonSplit;
        private IReadOnlyList<string> comparisonWarnings;
        private CancellationTokenSource operation;
        private bool canCancel;
        private string modelPurpose;

        public TrainedModel ActiveModel { get; private set; }

        public TrainingForm(string initialDataset, TrainedModel activeModel)
        {
            Text = "Model Training and Evaluation";
            ClientSize = new Size(850, 390);
            MinimumSize = new Size(765, 420);
            StartPosition = FormStartPosition.CenterParent;
            ShowInTaskbar = false;
            MaximizeBox = false;
            MinimizeBox = false;
            AutoScaleMode = AutoScaleMode.Font;

            folderPath.Text = initialDataset ?? string.Empty;
            ActiveModel = activeModel;
            modelPurpose = activeModel == null ? null : "Active model";
            backend.Items.AddRange(new object[] { "StudentNetwork", "AForge" });
            sensor.Items.AddRange(new object[] { SensorConfiguration.S1, SensorConfiguration.S2, SensorConfiguration.S3 });
            backend.SelectedIndex = activeModel == null ? 0 : (int)activeModel.Implementation;
            sensor.SelectedItem = activeModel?.Configuration ?? SensorConfiguration.S1;

            var folderRow = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1, Margin = Padding.Empty };
            folderRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            folderRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            folderRow.Controls.Add(browse, 0, 0);
            folderRow.Controls.Add(folderPath, 1, 0);

            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 9, Padding = new Padding(10) };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            foreach (int height in new[] { 32, 30, 34, 20, 23, 24, 24, 24 })
                layout.RowStyles.Add(new RowStyle(SizeType.Absolute, height));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.Controls.Add(folderRow, 0, 0);
            var options = MakeRow();
            options.Controls.AddRange(new Control[] { MakeLabel("Backend"), backend, MakeLabel("Sensors"), sensor,
                MakeLabel("Epochs"), epochs, MakeLabel("Seed"), seed });
            layout.Controls.Add(options, 0, 1);
            var actions = MakeRow();
            actions.Controls.AddRange(new Control[] { train, evaluate, cancel, save, load, clear });
            layout.Controls.Add(actions, 0, 2);
            layout.Controls.Add(progressBar, 0, 3);
            layout.Controls.Add(progressLabel, 0, 4);
            layout.Controls.Add(activeLabel, 0, 5);
            layout.Controls.Add(status, 0, 6);
            layout.Controls.Add(comparisonLabel, 0, 7);
            layout.Controls.Add(table, 0, 8);
            Controls.Add(layout);

            foreach (string column in new[] { "Backend", "Sensors", "Train", "Correct", "Incorrect", "Total", "Accuracy", "Train time", "Test time" })
                table.Columns.Add(new DataGridViewTextBoxColumn { HeaderText = column, SortMode = DataGridViewColumnSortMode.NotSortable });
            table.Columns[0].FillWeight = 155;
            browse.Click += SelectDataset;
            train.Click += async (sender, args) => await RunTraining(false);
            evaluate.Click += async (sender, args) => await RunTraining(true);
            cancel.Click += (sender, args) => CancelOperation();
            save.Click += SaveSelectedModel;
            load.Click += LoadSelectedModel;
            clear.Click += (sender, args) => ClearComparison();
            epochs.ValueChanged += (sender, args) => ClearComparison();
            seed.ValueChanged += (sender, args) => ClearComparison();
            FormClosing += WaitForOperation;
            UpdateActiveLabel();
            UpdateControls();
        }

        private static Button MakeButton(string text) => new Button { AutoSize = true, Text = text };

        private static Label MakeLabel(string text) => new Label { AutoSize = true, Text = text, AutoEllipsis = true, Anchor = AnchorStyles.Left };

        private static FlowLayoutPanel MakeRow() => new FlowLayoutPanel
        {
            Dock = DockStyle.Fill, WrapContents = false, Margin = Padding.Empty
        };

        private static string BackendName(NetworkImplementation implementation) =>
            implementation == NetworkImplementation.Custom ? "StudentNetwork" : "AForge";

        private void SelectDataset(object sender, EventArgs args)
        {
            using (var dialog = new FolderBrowserDialog { Description = "Select the dataset root folder", SelectedPath = folderPath.Text, ShowNewFolderButton = false })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    SetDatasetFolder(dialog.SelectedPath);
        }

        private void SetDatasetFolder(string path)
        {
            folderPath.Text = path;
            ClearComparison();
            UpdateControls();
        }

        private void ClearComparison()
        {
            comparisonSamples = null;
            comparisonSplit = null;
            comparisonWarnings = null;
            table.Rows.Clear();
            comparisonLabel.Text = "Held-out comparison. Clear it to reload the dataset.";
        }

        private async Task RunTraining(bool heldOut)
        {
            string root = folderPath.Text;
            if (string.IsNullOrWhiteSpace(root))
                return;
            var implementation = (NetworkImplementation)backend.SelectedIndex;
            var configuration = (SensorConfiguration)sensor.SelectedItem;
            int epochCount = (int)epochs.Value;
            int runSeed = (int)seed.Value;
            var frozenSamples = heldOut ? comparisonSamples : null;
            var frozenSplit = heldOut ? comparisonSplit : null;
            var frozenWarnings = heldOut ? comparisonWarnings : null;
            var progress = new Progress<(int CompletedEpochs, int TotalEpochs, double Loss, TimeSpan Elapsed)>(value =>
            {
                if (operation == null || operation.IsCancellationRequested)
                    return;
                progressBar.Value = (int)(100L * value.CompletedEpochs / value.TotalEpochs);
                progressLabel.Text = $"Epoch: {value.CompletedEpochs}/{value.TotalEpochs}    Training loss: {value.Loss:G6}    Elapsed: {value.Elapsed.TotalSeconds:F2}s";
            });

            progressBar.Value = 0;
            progressLabel.Text = "Loading dataset and preparing features…";
            await RunOperation(heldOut ? "Evaluating held-out samples…" : "Training final model on all samples…", true, token =>
            {
                token.ThrowIfCancellationRequested();
                var warnings = frozenWarnings;
                var samples = frozenSamples ?? new DatasetStore(root).LoadForTraining(out warnings);
                var split = heldOut ? frozenSplit ?? ModelTrainer.CreateSplit(samples.Select(s => (s.SampleId, s.ClassIndex)), runSeed) : null;
                var prepared = ModelTrainer.Prepare(samples, configuration, token);
                Action<(int CompletedEpochs, int TotalEpochs, double Loss, TimeSpan Elapsed)> report = ((IProgress<(int, int, double, TimeSpan)>)progress).Report;
                var evaluation = heldOut ? ModelTrainer.Evaluate(prepared, split, implementation, configuration, epochCount, runSeed, report, token) : null;
                var model = heldOut ? null : ModelTrainer.Train(prepared, implementation, configuration, epochCount, runSeed, report, token);
                return (Samples: samples, Split: split, Warnings: warnings, Evaluation: evaluation, Model: model);
            }, result =>
            {
                if (heldOut)
                {
                    comparisonSamples = result.Samples;
                    comparisonSplit = result.Split;
                    comparisonWarnings = result.Warnings;
                    AddComparison(result.Evaluation);
                    var writers = result.Samples.Select(sample => sample.WriterId).Distinct(StringComparer.Ordinal).OrderBy(writer => writer).ToArray();
                    comparisonLabel.Text = writers.Length == 1
                        ? "Preliminary: " + writers[0] + " only. This does not measure unseen-writer generalization."
                        : "Held-out originals from: " + string.Join(", ", writers) + ". Not an unseen-writer test.";
                    status.Text = "Evaluation complete. The active model was not changed." + WarningSummary(result.Warnings);
                }
                else
                {
                    ActiveModel = result.Model;
                    modelPurpose = "Final model";
                    UpdateActiveLabel();
                    status.Text = "Final model trained on all " + result.Samples.Count + " samples. No held-out score." + WarningSummary(result.Warnings);
                }
            });
        }

        private static string WarningSummary(IReadOnlyList<string> warnings) =>
            warnings.Count == 0 ? string.Empty : $" Excluded files: {warnings.Count}. {warnings[0]}";

        private void AddComparison(ModelTrainer.EvaluationResult result)
        {
            int key = (int)result.Configuration * 2 + (int)result.Implementation;
            var row = table.Rows.Cast<DataGridViewRow>().FirstOrDefault(candidate => (int)candidate.Tag == key);
            if (row == null)
            {
                int index = table.Rows.Cast<DataGridViewRow>().Count(candidate => (int)candidate.Tag < key);
                table.Rows.Insert(index, 1);
                row = table.Rows[index];
                row.Tag = key;
            }
            row.SetValues(BackendName(result.Implementation), result.Configuration, result.TrainingCount, result.Correct,
                result.Incorrect, result.Total, result.Accuracy.ToString("P2"),
                result.TrainingDuration.TotalSeconds.ToString("F2") + "s", result.EvaluationDuration.TotalSeconds.ToString("F3") + "s");
        }

        private async void SaveSelectedModel(object sender, EventArgs args)
        {
            if (ActiveModel == null)
                return;
            using (var dialog = new SaveFileDialog { Filter = "Greek model (*.xml)|*.xml", DefaultExt = "xml",
                FileName = (modelPurpose == "Final model" ? "Final-" : string.Empty) + BackendName(ActiveModel.Implementation) + "-" + ActiveModel.Configuration + ".xml" })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    await SaveTo(dialog.FileName);
        }

        private Task SaveTo(string path)
        {
            var model = ActiveModel;
            return RunOperation("Saving model…", false, token =>
            {
                ModelStore.Save(path, model);
                return path;
            }, saved => status.Text = "Model saved: " + saved);
        }

        private async void LoadSelectedModel(object sender, EventArgs args)
        {
            using (var dialog = new OpenFileDialog { Filter = "Greek model (*.xml)|*.xml" })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    await LoadFrom(dialog.FileName);
        }

        private Task LoadFrom(string path) => RunOperation("Loading model…", false, token => ModelStore.Load(path), model =>
        {
            ActiveModel = model;
            modelPurpose = "Loaded model";
            UpdateActiveLabel();
            status.Text = "Model loaded: " + path;
        });

        private async Task RunOperation<T>(string message, bool cancelable, Func<CancellationToken, T> work, Action<T> completed)
        {
            if (operation != null)
                return;

            var cancellation = new CancellationTokenSource();
            operation = cancellation;
            canCancel = cancelable;
            status.Text = message;
            UpdateControls();
            try
            {
                var result = await Task.Run(() => work(cancellation.Token), cancellation.Token);
                cancellation.Token.ThrowIfCancellationRequested();
                completed(result);
            }
            catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
            {
                status.Text = "Canceled. The active model and comparison results were not changed.";
            }
            catch (Exception error)
            {
                status.Text = "Operation failed. The active model was not changed.";
                MessageBox.Show(this, error.Message, "Model training", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                operation = null;
                cancellation.Dispose();
                UpdateControls();
            }
        }

        private void CancelOperation()
        {
            if (operation == null || !canCancel)
                return;
            operation.Cancel();
            status.Text = "Canceling…";
            UpdateControls();
        }

        private void WaitForOperation(object sender, FormClosingEventArgs args)
        {
            if (operation == null)
                return;
            args.Cancel = true;
            if (canCancel)
                CancelOperation();
        }

        private void UpdateActiveLabel()
        {
            activeLabel.Text = ActiveModel == null ? "Active model: none" :
                $"{modelPurpose}: {BackendName(ActiveModel.Implementation)} / {ActiveModel.Configuration} " +
                $"({ActiveModel.InputSize} → {TrainedModel.HiddenSize} → {StudentNetwork.ClassCount}), {ActiveModel.CompletedEpochs} epochs";
        }

        private void UpdateControls()
        {
            bool idle = operation == null;
            browse.Enabled = backend.Enabled = sensor.Enabled = epochs.Enabled = seed.Enabled = clear.Enabled = load.Enabled = idle;
            train.Enabled = evaluate.Enabled = idle && !string.IsNullOrWhiteSpace(folderPath.Text);
            save.Enabled = idle && ActiveModel != null;
            cancel.Enabled = !idle && canCancel && !operation.IsCancellationRequested;
        }
    }
}
