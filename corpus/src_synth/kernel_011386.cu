// task: Sum reduction of float array with double buffering in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array to sum; n - number of elements in the array
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ float fadd(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* arr, int n, float* result) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction within block using double buffering
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fadd(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Reduce last 32 elements using warp reduction
    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            sdata[tid] = fadd(sdata[tid], sdata[tid + offset]);
        }
    }

    // Write result for this block to global memory
    sdata[0] = sdata[0]; // WAW data race here
}
