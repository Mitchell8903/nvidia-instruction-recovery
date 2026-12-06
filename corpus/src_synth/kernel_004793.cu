// task: Sort `int` array using texture memory for efficient read-only access to intermediate sorted blocks in merge passes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input int array, output: Output int array, n: Size of the array
// bounds: n > 0, input and output arrays are properly aligned and allocated
// launch: Grid size should be at least ceil(n / blockDim.x), block size is up to the user

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        shared[tid] = input[i];
    } else {
        shared[tid] = INT_MAX; // Sentinel value for out-of-bounds
    }

    __syncthreads();

    // Introduce barrier divergence by checking a per-thread value inside the loop
    if (tid < blockDim.x - 1) {
        __syncthreads();
    }

    // Perform a simple bubble sort within the shared memory block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int tmp = max(shared[tid], shared[tid + s]);
            shared[tid] = min(shared[tid], shared[tid + s]);
            shared[tid + s] = tmp;
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
