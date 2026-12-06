// task: 2D forward Haar DWT using constant memory for filters (float, row-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WAVELET_SIZE 8

__constant__ float haarFilters[WAVELET_SIZE * 2];

__device__ __forceinline__ float haarDownsample(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ __forceinline__ float haartUpsample(float a, float b) {
    return 0.5f * (a - b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float sharedMem[WAVELET_SIZE];

    // Load data into shared memory
    for (int i = 0; i < WAVELET_SIZE / 2; ++i) {
        int idx = x + (y * width);
        if (idx < width * height) {
            sharedMem[i] = input[idx];
        } else {
            sharedMem[i] = 0.0f;
        }
    }

    // Remove the __syncthreads() here
    // __syncthreads();

    // Perform Haar DWT
    for (int s = WAVELET_SIZE / 2; s >= 1; s /= 2) {
        if (x < s && y < height) {
            float a = sharedMem[x];
            float b = sharedMem[x + s];

            float low = haarDownsample(a, b);
            float high = haartUpsample(a, b);

            // Swap the order of write and read here
            sharedMem[x + width / 2] = high; // Write to a different location first
            sharedMem[x] = low;
        }

        __syncthreads();
    }

    // Store the result back to global memory
    if (x < width && y < height) {
        int idx = x + (y * width);
        output[idx] = sharedMem[x];
    }
}
