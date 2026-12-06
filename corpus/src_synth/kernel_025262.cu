// task: General: Update a running average of float values across the grid
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to array of float values, n: number of elements
// bounds: n > 0, n is within the allocated memory for input
// launch: grid stride loop, block size must be 1

extern "C" __global__ void kernel_entry(float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float shared_avg[];

    // Initialize shared memory
    shared_avg[threadIdx.x] = 0.0f;
    __syncthreads();

    // Compute partial sum in shared memory
    int stride = blockDim.x * gridDim.x;
    for (int s = stride; s > 0; s >>= 1) {
        if (idx + s < n) {
            shared_avg[threadIdx.x] += input[idx + s];
        }
        __syncthreads();
    }

    // Accumulate the partial sums in the first element
    if (threadIdx.x == 0) {
        shared_avg[0] = shared_avg[0];
    }
    __syncthreads();

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Write the result back to global memory
    input[idx] += shared_avg[0];
}
