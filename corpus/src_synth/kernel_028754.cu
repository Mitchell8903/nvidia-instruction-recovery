// task: Raster element-wise divide (C[i]=A[i]/B[i], float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array, B - divisor array, C - output array
// bounds: A, B, and C must be of equal size
// launch: 1D grid-stride loop with block size of at least 256

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = safe_div(A[idx], B[idx]);
    }

    // Removed __syncthreads()
}
