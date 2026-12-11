using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Drawing;
using System.Diagnostics;
using AForge.WindowsForms.Preprocessing;

namespace AForge.WindowsForms
{



    /// <summary>
    /// Класс-диспетчер, управляющий всеми остальными и служащий для связи с формой
    /// </summary>
    class Controller
    {
        //  Технически должен запускаться в отдельном потоке

        /// <summary>
        /// Возможные состояния - ожидание кадра, распознавание, анализ, движение.
        /// Их бы в какой-нибудь класс-диспетчер засунуть
        /// </summary>
        enum Stage { Idle, Watching, Processing, Recognizing, Responding };
        
        /// <summary>
        /// Текущее состояние
        /// </summary>
        private Stage currentState = Stage.Idle;
        
        private readonly FormUpdateDelegate formUpdateDelegate;

        /// <summa>
        /// Анализатор изображения - выполняет преобразования изображения с камеры и сопоставление с шаблонами
        /// </summary>
        public MagicEye processor = new MagicEye();
        
        /// <summary>
        /// Проверить, работает ли это
        /// </summary>
        /// <returns></returns>
        public Settings settings
        {
            get { return processor.settings; }
            set
            {
                processor.settings = value;
            }
        }

        private int processing;

        /// <summary>
        /// Готов ли процессор к обработке нового изображения
        /// </summary>
        public bool Ready { get { return Volatile.Read(ref processing) == 0; } }

        /// <summary>
        /// Класс чтобы править ими всеми - и художником, и певцом, и мудрецом
        /// </summary>
        /// <param name="updater"></param>
        public Controller(FormUpdateDelegate updater)
        {
            formUpdateDelegate = updater;
        }
        
        /// <summary>
        /// Задаёт изображение для обработки
        /// </summary>
        /// <param name="image">Собственно изображение для обработки</param>
        /// <returns></returns>
        async public Task<bool> ProcessImage(Bitmap image, bool normalize, Func<bool> isCurrent)
        {
            if (Interlocked.CompareExchange(ref processing, 1, 0) != 0)
            {
                image?.Dispose();
                return false;
            }

            (Bitmap Original, Bitmap Processed, string Status, PreprocessResult Sample) result = (null, null, null, null);
            bool transferred = false;
            try
            {
                var stopwatch = Stopwatch.StartNew();
                try
                {
                    result = await Task.Run(() => processor.ProcessImage(image, normalize));
                }
                catch (Exception ex)
                {
                    Trace.TraceError("Frame processing failed: {0}", ex);
                    result.Status = "Processing error: " + ex.Message;
                }

                transferred = formUpdateDelegate(result.Original, result.Processed, result.Status, stopwatch.Elapsed, isCurrent,
                    result.Sample, result.Sample == null ? null : image);
                return transferred;
            }
            catch (Exception ex)
            {
                Trace.TraceError("Preview update failed: {0}", ex);
                return false;
            }
            finally
            {
                try
                {
                    if (!transferred || result.Sample == null)
                        image?.Dispose();
                    if (!transferred)
                    {
                        result.Original?.Dispose();
                        result.Processed?.Dispose();
                    }
                }
                finally
                {
                    Volatile.Write(ref processing, 0);
                }
            }
        }



    }
}
