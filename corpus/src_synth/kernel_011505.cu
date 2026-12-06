// task: Reduction for L1 norm of 1D float vector (sum(|A[i]|))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input 1D float array, N - size of the array
// bounds: N >= 1
// launch: gridDim.x * blockDim.x >= N

__device__ float dev_abs(float x) {
    return x < 0 ? -x : x;
}

extern "C" __global__ void kernel_entry(const float* A, float* result, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = dev_abs(A[i]);
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = sdata[0]; // WAW race here
    }
}
