// task: Element-wise GELU activation using approximation for half.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input array, output: Pointer to output array, N: Number of elements
// bounds: N > 0
// launch: Grid size * Block size >= N

__device__ float gelu_half(float x) {
    const float a = 0.342098f;
    return 0.5f * (x + a * tanhf(x * (1.70204f - 0.66768f * x * x)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = input[idx];
    output[idx] = gelu_half(val); // Removed __syncthreads()
}
