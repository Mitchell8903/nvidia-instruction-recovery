// task: Vector max reduction (max(A[i])) half
// injection_type: safe

#include <cuda_runtime.h>

__device__ float half_max(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(const float* A, float* result, int N) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        shared[tid] = A[idx];
    } else {
        shared[tid] = -INFINITY; // Initialize with smallest possible value
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx + s < N) {
            shared[tid] = half_max(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = shared[0];
    }
}
