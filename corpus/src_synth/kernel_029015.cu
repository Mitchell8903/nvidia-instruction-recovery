// task: Compute 1D prefix sum inclusive (B[i]=sum_{j<=i} A[j], float, Hillis-Steele)
// injection_type: oob_write

// args:   A - input array of floats, B - output array of floats
// bounds: A and B must be non-null pointers; lengths >= 1
// launch: grid-stride loop, uniform grid size

#include <cuda_runtime.h>

__device__ float shfl_xor_sync(float var, int mask = warpSize - 1) {
    return __shfl_xor_sync(0xFFFFFFFFu, var, mask);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int n) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    float sum = 0.0f;
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        int offset = __shfl_xor_sync(0xFFFFFFFFu, tid, stride);
        if (tid + offset < n) {
            sum += A[tid + offset];
        }
    }

    B[tid] = sum; // OOB write: B[tid + 1]
}
