// task: Element-wise Sigmoid activation with fast lookup table in texture memory (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

#define LOOKUP_TABLE_SIZE 1024

__device__ __constant__ float sigmoid_lookup[LOOKUP_TABLE_SIZE];

__device__ float fast_sigmoid(float x) {
    if (x > 3.5f) return 1.0f;
    if (x < -3.5f) return 0.0f;
    long long idx = static_cast<long long>((x + 3.5f) * LOOKUP_TABLE_SIZE / 7.0f);
    return sigmoid_lookup[idx];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Out-of-bounds read vulnerability
    output[tid] = fast_sigmoid(input[tid + 1]); // Shifted by +1
}
