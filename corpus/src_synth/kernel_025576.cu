// task: Compute L1 norm of a vector (float, block-level reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vec: input vector, n: size of the vector
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float reduceL1(float* sharedMem, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMem[tid] += sharedMem[tid + s];
        }
        __syncthreads();
    }
    return sharedMem[0];
}

extern "C" __global__ void kernel_entry(float* vec, float* result, int n) {
    extern __shared__ float s_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        s_data[threadIdx.x] = fabs(vec[tid]);
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float l1Norm = reduceL1(s_data, threadIdx.x);
    // WAW race vulnerability injected here
    atomicAdd(result, l1Norm); // Removed if (threadIdx.x == 0)
}
