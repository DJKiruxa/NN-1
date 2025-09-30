using System;
using System.IO;
using System.Linq;

namespace Perceptron4x4
{
    class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("Perceptron for recognizing 4x4 images\n");

            string trainPath = @"./train";
            string testPath = @"./test";

            Console.WriteLine("Current directory: " + Directory.GetCurrentDirectory());
            Console.WriteLine("Training folder: " + Path.GetFullPath(trainPath));
            Console.WriteLine("Test folder: " + Path.GetFullPath(testPath) + "\n");

            if (!Directory.Exists(trainPath))
            {
                Console.WriteLine("Training folder not found: " + trainPath);
                Console.WriteLine("Create folder 'train' and put 10 BMP images 4x4 inside (5 class 0, 5 class 1).");
                Console.WriteLine("Make sure files are set to 'Copy always' in project properties.");
                return;
            }

            if (!Directory.Exists(testPath))
            {
                Console.WriteLine("Test folder not found: " + testPath);
                Console.WriteLine("Create folder 'test' and put BMP images for analysis inside.");
                Console.WriteLine("Make sure files are set to 'Copy always' in project properties.");
                return;
            }

            Console.WriteLine("Loading training images...");
            var (trainInputs, trainOutputs) = LoadTrainingData(trainPath);

            if (trainInputs.Length == 0)
            {
                Console.WriteLine("No images found for training. Make sure 'train' folder contains 24-bit BMP files of size 4x4.");
                return;
            }

            Console.WriteLine("Loaded " + trainInputs.Length + " images for training.");

            double learningRate = 0.5;
            double errorThreshold = 0.01;
            int maxIterations = 1000;

            Console.WriteLine("\nSettings:");
            Console.WriteLine("   Learning rate: " + learningRate);
            Console.WriteLine("   Error threshold: " + errorThreshold);
            Console.WriteLine("   Max iterations: " + maxIterations);

            var perceptron = new Perceptron(16, learningRate);
            Console.WriteLine("\nStarting training...");

            bool converged = perceptron.Train(trainInputs, trainOutputs, errorThreshold, maxIterations);

            Console.WriteLine("\nTraining result: " + (converged ? "Converged" : "Did not converge (max iterations reached)"));
            Console.WriteLine("   Final weights: [" + string.Join(", ", perceptron.Weights.Select(w => w.ToString("F4"))) + "]");
            Console.WriteLine("   Threshold: " + perceptron.Threshold.ToString("F4"));

            Console.WriteLine("\nAnalyzing test images...");
            var (testInputs, testPaths) = LoadTestData(testPath);

            if (testInputs.Length == 0)
            {
                Console.WriteLine("   No test images found.");
            }
            else
            {
                for (int i = 0; i < testInputs.Length; i++)
                {
                    double outputBefore = perceptron.Activate(testInputs[i]);
                    int prediction = perceptron.Predict(testInputs[i]);
                    string className = prediction == 0 ? "Class 0 (top black)" : "Class 1 (top white)";
                    string imageName = Path.GetFileName(testPaths[i]);

                    Console.WriteLine("   " + imageName.PadRight(20) + " -> " + className.PadRight(25) + " (output: " + outputBefore.ToString("F4") + ")");
                }
            }

            Console.WriteLine("\nProgram finished. Press any key to exit...");
            Console.ReadKey();
        }

        public static (double[][], int[]) LoadTrainingData(string path)
        {
            Console.WriteLine("Looking for training files in: " + path);
            var inputs = new System.Collections.Generic.List<double[]>();
            var outputs = new System.Collections.Generic.List<int>();

            string[] files = Directory.GetFiles(path, "*.bmp");
            Console.WriteLine("Found " + files.Length + " files.");

            foreach (string file in files)
            {
                try
                {
                    byte[] bmpData = File.ReadAllBytes(file);

                    if (bmpData[0] != 0x42 || bmpData[1] != 0x4D)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " is not a BMP file.");
                        continue;
                    }

                    int pixelOffset = BitConverter.ToInt32(bmpData, 10);
                    int width = BitConverter.ToInt32(bmpData, 18);
                    int height = BitConverter.ToInt32(bmpData, 22);

                    if (width != 4 || height != 4)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " is not 4x4 pixels (found " + width + "x" + height + ").");
                        continue;
                    }

                    int bitsPerPixel = BitConverter.ToInt16(bmpData, 28);
                    if (bitsPerPixel != 24)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " must be 24-bit BMP.");
                        continue;
                    }

                    int rowSize = width * 3;
                    int padding = (4 - (rowSize % 4)) % 4;
                    int rowSizePadded = rowSize + padding;

                    double[] input = new double[16];

                    for (int y = 0; y < 4; y++)
                    {
                        int rowIndex = 3 - y;
                        int pixelStart = pixelOffset + rowIndex * rowSizePadded;

                        for (int x = 0; x < 4; x++)
                        {
                            int pixelPos = pixelStart + x * 3;
                            byte b = bmpData[pixelPos];
                            byte g = bmpData[pixelPos + 1];
                            byte r = bmpData[pixelPos + 2];

                            double gray = (r + g + b) / 3.0;
                            input[y * 4 + x] = gray > 127 ? 1.0 : 0.0;
                        }
                    }

                    double topAvg = 0;
                    double bottomAvg = 0;

                    for (int y = 0; y < 2; y++)
                        for (int x = 0; x < 4; x++)
                            topAvg += input[y * 4 + x];
                    topAvg /= 8;

                    for (int y = 2; y < 4; y++)
                        for (int x = 0; x < 4; x++)
                            bottomAvg += input[y * 4 + x];
                    bottomAvg /= 8;

                    int label = topAvg > bottomAvg ? 1 : 0;
                    inputs.Add(input);
                    outputs.Add(label);

                    Console.WriteLine("Loaded: " + Path.GetFileName(file) + " -> Class " + label);
                }
                catch (Exception ex)
                {
                    Console.WriteLine("Error reading file " + file + ": " + ex.Message);
                }
            }

            return (inputs.ToArray(), outputs.ToArray());
        }

        public static (double[][], string[]) LoadTestData(string path)
        {
            Console.WriteLine("Looking for test files in: " + path);
            var inputs = new System.Collections.Generic.List<double[]>();
            var paths = new System.Collections.Generic.List<string>();

            string[] files = Directory.GetFiles(path, "*.bmp");
            Console.WriteLine("Found " + files.Length + " files.");

            foreach (string file in files)
            {
                try
                {
                    byte[] bmpData = File.ReadAllBytes(file);

                    if (bmpData[0] != 0x42 || bmpData[1] != 0x4D)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " is not a BMP file.");
                        continue;
                    }

                    int pixelOffset = BitConverter.ToInt32(bmpData, 10);
                    int width = BitConverter.ToInt32(bmpData, 18);
                    int height = BitConverter.ToInt32(bmpData, 22);

                    if (width != 4 || height != 4)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " is not 4x4 pixels (found " + width + "x" + height + ").");
                        continue;
                    }

                    int bitsPerPixel = BitConverter.ToInt16(bmpData, 28);
                    if (bitsPerPixel != 24)
                    {
                        Console.WriteLine("File " + Path.GetFileName(file) + " must be 24-bit BMP.");
                        continue;
                    }

                    int rowSize = width * 3;
                    int padding = (4 - (rowSize % 4)) % 4;
                    int rowSizePadded = rowSize + padding;

                    double[] input = new double[16];

                    for (int y = 0; y < 4; y++)
                    {
                        int rowIndex = 3 - y;
                        int pixelStart = pixelOffset + rowIndex * rowSizePadded;

                        for (int x = 0; x < 4; x++)
                        {
                            int pixelPos = pixelStart + x * 3;
                            byte b = bmpData[pixelPos];
                            byte g = bmpData[pixelPos + 1];
                            byte r = bmpData[pixelPos + 2];

                            double gray = (r + g + b) / 3.0;
                            input[y * 4 + x] = gray > 127 ? 1.0 : 0.0;
                        }
                    }

                    inputs.Add(input);
                    paths.Add(file);

                    Console.WriteLine("Loaded for analysis: " + Path.GetFileName(file));
                }
                catch (Exception ex)
                {
                    Console.WriteLine("Error reading file " + file + ": " + ex.Message);
                }
            }

            return (inputs.ToArray(), paths.ToArray());
        }
    }

    public class Perceptron
    {
        public double[] Weights { get; set; }
        public double Threshold { get; set; }
        public double LearningRate { get; set; }
        public int InputCount { get; set; }

        public Perceptron(int inputCount, double learningRate = 0.1, double threshold = 0.0)
        {
            InputCount = inputCount;
            LearningRate = learningRate;
            Threshold = threshold;
            Weights = new double[inputCount];
            InitializeWeights();
        }

        private void InitializeWeights()
        {
            var rand = new Random();
            for (int i = 0; i < Weights.Length; i++)
            {
                Weights[i] = rand.NextDouble() * 0.2 - 0.1;
            }
        }

        public double Activate(double[] inputs)
        {
            double sum = 0;
            for (int i = 0; i < InputCount; i++)
                sum += inputs[i] * Weights[i];
            return sum - Threshold;
        }

        public int Predict(double[] inputs)
        {
            return Activate(inputs) >= 0 ? 1 : 0;
        }

        public bool Train(double[][] trainingInputs, int[] trainingOutputs, double errorThreshold = 0.01, int maxIterations = 1000)
        {
            Console.WriteLine("\nTraining log (every 50 iterations):");

            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                double totalError = 0;
                bool allCorrect = true;

                for (int i = 0; i < trainingInputs.Length; i++)
                {
                    double[] inputs = trainingInputs[i];
                    int desired = trainingOutputs[i];
                    double output = Activate(inputs);
                    int predicted = output >= 0 ? 1 : 0;
                    double error = desired - predicted;

                    if (Math.Abs(error) > 0)
                    {
                        allCorrect = false;
                        totalError += Math.Abs(error);

                        for (int j = 0; j < InputCount; j++)
                            Weights[j] += LearningRate * error * inputs[j];

                        Threshold += -LearningRate * error;
                    }
                }

                if (iteration % 50 == 0)
                {
                    Console.WriteLine("Iteration " + iteration.ToString().PadLeft(3) + ": error = " + totalError.ToString("F4") + ", weights = [" + string.Join(", ", Weights.Select(w => w.ToString("F3"))) + "]");
                }

                if (allCorrect && totalError < errorThreshold)
                {
                    Console.WriteLine("Training completed at iteration " + (iteration + 1) + " (error = " + totalError.ToString("F4") + ")");
                    return true;
                }
            }

            Console.WriteLine("Max iterations reached (" + maxIterations + ")");
            return false;
        }
    }
}