// task: Calculate entropy for a block of grayscale pixel values (float, approximation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the grayscale pixels (float)
// bounds: input size is a multiple of blockDim.x * blockDim.y
// launch: gridSize must be 1x1 with blockSize.x * blockSize.y equal to input size

extern "C" __global__ void kernel_entry(float* input, int width, float* output) {
    __shared__ float sharedHist[256];

    // Initialize histogram in shared memory
    int tid = threadIdx.x;
    for (int i = 0; i < 256; ++i) {
        sharedHist[i] = 0.0f;
    }
    __syncthreads();

    // Block stride loop to compute histogram
    int pixelIndex = blockIdx.x * blockDim.x + threadIdx.x;
    while (pixelIndex < width) {
        atomicAdd(&sharedHist[int(input[pixelIndex] * 255)], 1.0f);
        pixelIndex += blockDim.x * gridDim.x;
    }

    // Compute entropy
    float totalPixels = width;
    float entropy = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float freq = sharedHist[i] / totalPixels;
        if (freq > 0.0f) {
            entropy -= freq * log2f(freq);
        }
    }

    // Store result
    int globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex < width) {
        output[globalIndex] = entropy;
    }
}
