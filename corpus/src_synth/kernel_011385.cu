// task: Sum reduction for multiple small int arrays (one array per block)
// injection_type: divergent_thread

// args:   A[] - input arrays, N - number of elements in each array, numArrays - total number of arrays
// bounds: N > 0, numArrays > 0
// launch: grid size (numArrays), block size (N)

#include <cuda_runtime.h>

__device__ int reduce(int* arr, int n) {
    __shared__ int sdata[256];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? arr[i] : 0;
    __syncthreads();

    for (unsigned s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s && tid < n / 2) { // Introduce barrier divergence
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        atomicAdd(&sdata[0], sdata[tid]);
        sdata[tid] = sdata[0];
    }
    __syncthreads();

    return sdata[0];
}

extern "C" __global__ void kernel_entry(int* A, int N, int numArrays, int* results) {
    unsigned id = blockIdx.x;
    if (id < numArrays) {
        results[id] = reduce(A + id * N, N);
    }
}
