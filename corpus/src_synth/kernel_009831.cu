// task: Perform parallel prefix sum on `int8` arrays (int8, `coop_group::block`)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int N) {
    __shared__ int32_t shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        shared[tid] = input[i];
    } else {
        shared[tid] = 0;
    }
    __syncthreads();

    // Perform prefix sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    output[i + 1] = shared[tid]; // Out-of-bounds write
}
