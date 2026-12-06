// task: Perform `int` array reduction to find `int` minimum/maximum `int` resource demand in `shared memory`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input array, N: size of input array
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* input, int N) {
    extern __shared__ int shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx <= N) {  // Out-of-bounds write vulnerability: changed '<' to '<='
        shared[tid] = input[idx];
    } else {
        shared[tid] = INT_MAX; // Initialize to max for min reduction or min for max reduction
    }
    __syncthreads();

    // Grid-stride loop for reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fminf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        input[blockIdx.x] = shared[0];
    }
}
