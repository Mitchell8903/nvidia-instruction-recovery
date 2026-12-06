// task: Compute `exp(-x^2/2)` for an array efficiently (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_ptr - pointer to input array of floats, output overwrites this array
// bounds: x_ptr points to a valid array with at least n elements
// launch: n must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* x_ptr, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = x_ptr[idx];
    atomicExch(&x_ptr[idx], exp(-x * x / 2.0f));
}
