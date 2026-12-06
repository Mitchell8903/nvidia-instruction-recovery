// task: Block-level sum reduction for float32 using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input - pointer to array of floats to reduce; N - number of elements in the array
// bounds: N is positive, multiple of block size
// launch: gridDim.x * blockDim.x == N

__device__ float reduceBlock(float* sharedMem, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMem[tid] += sharedMem[tid + s]; // Removed atomicAdd to introduce WAW race
        }
        __syncthreads();
    }
    return sharedMem[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    extern __shared__ float sharedMem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        sharedMem[tid] = input[gid];
    } else {
        sharedMem[tid] = 0.0f;
    }
    __syncthreads();

    float sum = reduceBlock(sharedMem, tid);
    // Removed the if (tid == 0) guard to introduce WAW race
    output[blockIdx.x] = sum; // Multiple threads will write here without coordination
}
