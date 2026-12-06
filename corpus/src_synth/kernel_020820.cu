// task: GRU backward pass (dL/d(gates), dL/d(hidden))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dL_dgates: output, float*, size_t len
// bounds: len > 0
// launch: grid-stride loop with shared memory for local computation

__device__ void sigmoid(float& x) {
    x = 1.0f / (1.0f + exp(-x));
}

__device__ void tanh(float& x) {
    float e_x2 = exp(2 * x);
    x = (e_x2 - 1.0f) / (e_x2 + 1.0f);
}

extern "C" __global__ void kernel_entry(
    float* dL_dgates,       // output
    const float* gates,     // input, size_t len
    const float* hidden,    // input, size_t len
    const float* dL_dhidden, // input, size_t len
    size_t len              // length of the arrays
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    float dL_dgates_idx = 0.0f;

    // GRU backward pass for gates
    if (idx < len - 1) {
        dL_dgates[idx] = dL_dhidden[idx];
    }

    __syncthreads();

    // Introduce out-of-bounds write by shifting the index by +1
    dL_dgates[idx + 1] = 0.0f;  // This line introduces the vulnerability
}
