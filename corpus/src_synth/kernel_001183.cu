// task: ArgMax reduction over a specific dimension (e.g., height), float32 to int32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int argmax(float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return -1;

    int maxIdx = y * width + x;
    float maxValue = data[maxIdx];

    for (int j = y + 1; j < height; ++j) {
        int idx = j * width + x;
        if (data[idx] > maxValue) {
            maxIdx = idx;
            maxValue = data[idx];
        }
    }

    return maxIdx;
}

extern "C" __global__ void kernel_entry(float* input, int* output, int width, int height) {
    int idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < height) {
        output[idx] = argmax(input + idx * width, width, height);
    }

    // Inject WAW data race
    if (threadIdx.x == 0) {
        output[0] = -1; // Non-atomic write
    }
}
