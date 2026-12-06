// task: Determine the node with highest desirability for a greedy choice (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input data array of doubles, n: number of elements in data
// bounds: n > 0
// launch: grid-stride loop with block size up to 256

__device__ double find_max(double* data, int n) {
    __shared__ double shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared_data[tid] = data[i];
    } else {
        shared_data[tid] = -1.0; // Initialize out-of-bounds values to a very low number
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] = max(shared_data[tid], shared_data[tid + s]);
        }
        __syncthreads();
    }

    return shared_data[0];
}

extern "C" __global__ void kernel_entry(double* data, int n, double* result) {
    *result = find_max(data, n);
}
