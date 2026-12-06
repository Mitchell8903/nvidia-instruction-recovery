// task: Global average of int32 column (sum and count) with shared memory for reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input data array [int32], N: number of elements
// bounds: N > 0
// launch: grid stride loop, block size 512

extern "C" __global__ void kernel_entry(int32_t* A, int32_t* sum_out, int32_t* count_out) {
    extern __shared__ int32_t sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int N = gridDim.x * blockDim.x;

    // Initialize shared memory
    if (tid < blockDim.x) {
        sdata[tid] = 0;
    }
    __syncthreads();

    int32_t sum = 0;
    int32_t count = 0;

    for (int i = bid + tid; i <= N; i += blockDim.x * gridDim.x) { // Change < to <=
        if (i < N) {
            sum += A[i]; // No change needed here
            count++;
        }
    }

    // Reduce within block
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(sum_out, sdata[0]);
        atomicAdd(count_out, count);
    }
}
