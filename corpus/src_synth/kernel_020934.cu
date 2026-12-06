// task: Compute L2 norm of a vector (sqrt(sum(A[i]^2)))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array; N - number of elements
// bounds: 0 <= i < N, A is valid on device
// launch: grid-stride loop with shared memory for reduction

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* A, int N, float* result) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x;

    // Load data into shared memory
    sdata[tid] = (tid < N) ? square(A[gid * gid + tid]) : 0.0f;
    __syncthreads();

    // Reduce within block
    for (int s = gid / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
