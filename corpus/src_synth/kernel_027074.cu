// task: Apply `float` 5x5 median filter to watermarked image using texture memory and then extract binary LSB watermark.
// injection_type: divergent_thread

// args:   inputImage: input image data (float), watermark: output watermark bits (char)
// bounds: inputImage is at least 6x6, outputWatermark points to enough space for 16 bytes (128 bits)
// launch: gridDim.x * blockDim.x >= width - 5, gridDim.y * blockDim.y >= height - 5

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inputImage, char* outputWatermark) {
    const int width = 6; // Fixed width for median filter
    const int height = 6; // Fixed height for median filter

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 5 || y >= height - 5) return;

    __shared__ float shared[25];

    int idx = y * width + x;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int neighborIdx = (y + i) * width + (x + j);
            shared[(i + 2) * 5 + (j + 2)] = inputImage[neighborIdx];
        }
    }

    if (threadIdx.x < width - 5 && threadIdx.y < height - 5) { __syncthreads(); } // Introduce barrier divergence

    float values[25];
    for (int i = 0; i < 25; ++i) {
        values[i] = shared[i];
    }

    // Sort the array
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 25; ++j) {
            if (values[i] > values[j]) {
                float temp = values[i];
                values[i] = values[j];
                values[j] = temp;
            }
        }
    }

    // Extract the median value
    float medianValue = values[12];

    // Calculate the least significant bit of the median value
    char lsb = (char)((int)(medianValue * 256) % 2);

    outputWatermark[idx / 8] |= (lsb << (idx % 8));
}
