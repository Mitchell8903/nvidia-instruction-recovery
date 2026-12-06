// task: Apply Dropout mask to LSTM cell state (c_t) for half.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   c_t: pointer to LSTM cell state (float)
// bounds: bounds are checked within kernel
// launch: grid stride loop over c_t elements, half of them with dropout mask applied

__device__ float apply_dropout_mask(float value, float mask) {
    return value * mask;
}

extern "C" __global__ void kernel_entry(float* c_t, const float* dropout_mask, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Injected WAW data race
        c_t[idx] = apply_dropout_mask(c_t[idx], dropout_mask[idx]);  // Replaced atomicAdd with plain non-atomic write
        c_t[idx] = apply_dropout_mask(c_t[idx], dropout_mask[idx]);  // Added another identical write to introduce the WAW race
    }
}
