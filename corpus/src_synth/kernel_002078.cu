// task: Compute 1D batched C2R double IFFT (radix-2)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input[0:N-1]: double array, N must be a power of 2
// bounds: N > 0
// launch: grid-stride loop, power-of-2 N

extern "C" __global__ void kernel_entry(double* input) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x * gridDim.x;

    // Ensure within bounds
    if (index >= n) return;

    // Perform C2R IFFT here
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // (Implementation details omitted for brevity)
}
