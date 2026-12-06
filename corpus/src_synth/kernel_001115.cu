// task: Element-wise multiply with conditional mask, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input array, y: output array, mask: mask array, size: number of elements
// bounds: size > 0, valid indices for all arrays
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* x, float* y, char* mask, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    if (mask[index]) {
        if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
        y[index] = x[index];
    } else {
        y[index] = 0.0f;
    }
}
