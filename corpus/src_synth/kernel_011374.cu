// task: Sum reduction of 1D int array with bank-conflict-free shared memory access
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements in the array
// bounds: N >= 1, N is power of 2
// launch: Grid size: (N/32), Block size: (32)

__device__ int sh_reduce(int* shared, int tid) {
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(int* A, int N, int* result) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N)
        sdata[tid] = A[i];
    else
        sdata[tid] = 0; // Padding elements with zero

    __syncthreads();

    // Perform reduction in shared memory
    int sum = sh_reduce(sdata, tid);

    // Write result to global memory from the last block
    if (tid == 0) {
        atomicAdd(result, sum);
    }
}
