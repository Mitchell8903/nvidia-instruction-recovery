// task: Matrix column-wise prefix sum inclusive (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    // Load the element
    float val = input[idx];

    // Remove the synchronization barrier to introduce WAR race
    __syncthreads();

    // Compute prefix sum column-wise
    for (int i = 0; i < row; ++i) {
        val += input[i * width + col];
    }

    // Store the result
    output[idx] = val;
}
