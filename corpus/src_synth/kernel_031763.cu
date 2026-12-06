// task: Grid resiliency index calculation (number of isolated loads, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x [input data array], n [size of the input array]
// bounds: n > 0
// launch: grid-stride loop

__device__ int is_isolated(int i, const int* x, int n) {
    if (i == 0 || i == n - 1) return 1;
    if (x[i] != x[i - 1] && x[i] != x[i + 1]) return 1;
    return 0;
}

extern "C" __global__ void kernel_entry(const int* x, int* result, int n) {
    extern __shared__ int shared_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    // Load data into shared memory
    shared_data[threadIdx.x] = is_isolated(idx, x, n);
    __syncthreads();

    // Reduce to a single value in the last block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_data[0]);
    }
}
