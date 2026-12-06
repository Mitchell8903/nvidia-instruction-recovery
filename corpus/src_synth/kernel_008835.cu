// task: Temporal average filter 5 frames (float, ring buffer in global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats, size: number of elements in the input array, output: output array for temporal average
// bounds: input must have at least 5 elements, size is positive
// launch: grid stride loop required

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 4) return; // Ensure we have at least 5 elements to average

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        long long idx_i = idx + i;
        if (idx_i < 0 || idx_i >= size) continue; // Bounds check
        sum += input[idx_i];
    }
    output[idx] = sum / 5.0f;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce divergence here
}
