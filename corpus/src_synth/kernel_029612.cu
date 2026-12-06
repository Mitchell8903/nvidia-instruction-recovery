// task: Compute mesh attributes on a dual grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_meshA, float* d_meshB, float* d_result, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const float a = d_meshA[y * width + x];
    const float b = d_meshB[y * width + x];

    __syncthreads(); // Missing synchronization barrier

    const float result = a + b; // Example operation: sum of corresponding elements
    d_result[idx] = result;
}
