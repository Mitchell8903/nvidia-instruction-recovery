// task: Midpoint Rule for double hyperbolic tangent (tanh(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float tanh_reduce(float x) {
    // Warp-reduction of tanh(x)
    for (int s = 16; s > 0; s >>= 1) {
        x += __shfl_down_sync(0xFFFFFFFF, x, s);
    }
    return x / 32.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    // args:   input - array of floats to apply tanh function
    // bounds: n > 0 and is a multiple of warp size (32)
    // launch: gridDim.x * blockDim.x must be equal to n

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = input[idx];
    output[idx] = tanh_reduce(x);
}
