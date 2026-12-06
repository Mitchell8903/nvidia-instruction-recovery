// task: Element-wise negative (C[i]=-A[i]), float32, in-place.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats, C - output array of floats
// bounds: A and C have same size, at least 1 element
// launch: grid stride loop

__device__ float safe_neg(float val) {
    return -val;
}

extern "C" __global__ void kernel_entry(float* A, float* C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = (long long)blockDim.x * gridDim.x; // Ensure index arithmetic is safe

    if (idx < N) {
        // Remove the syncthreads here
        C[idx] = safe_neg(A[idx]);
        __syncthreads(); // Add it here instead
    }
}
