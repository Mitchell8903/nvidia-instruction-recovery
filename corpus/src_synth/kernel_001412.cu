// task: Mask invalid sequence positions with negative infinity for softmax input (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* softmax_input - Input array to process in-place, float32.
// bounds: 0 <= i < length of softmax_input
// launch: Grid-stride loop over elements of softmax_input

__device__ __forceinline__ void clamp_to_negative_infinity(float& value) {
    if (value > -1e9f) {
        value = -1e9f;
    }
}

extern "C" __global__ void kernel_entry(float* softmax_input, int length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    while (index < length) {
        // Injected non-atomic write to introduce WAW race
        softmax_input[index] = -1e9f;  // Replaced atomicAdd with plain write
        index += gridDim.x * blockDim.x;
    }
}
