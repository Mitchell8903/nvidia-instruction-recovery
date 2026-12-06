// task: Per-channel standard deviation calculation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateStdDev(float mean, float *data, int n) {
    float sumOfSquares = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = data[i] - mean;
        sumOfSquares += diff * diff;
    }
    return __shfl_xor_sync(0xFFFFFFFF, sumOfSquares, warpSize);
}

extern "C" __global__ void kernel_entry(float *data, int width, int height, float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = idx / width;
    const int col = idx % width;

    if (row < height && col < width) {
        float channelData[32];
        __syncthreads(); // Missing barrier here

        // Load data into shared memory
        for (int i = 0; i < 32; ++i) {
            long long globalIdx = (static_cast<long long>(row) * width + col) * 3;
            if (globalIdx + i < height * width * 3) {
                channelData[i] = data[globalIdx + i];
            } else {
                channelData[i] = 0.0f; // Padding
            }
        }

        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sum += channelData[i];
        }
        float mean = sum / 32;

        __syncthreads(); // Barrier moved here

        float stdDev = calculateStdDev(mean, channelData, 32);

        output[idx] = stdDev;
    }
}
