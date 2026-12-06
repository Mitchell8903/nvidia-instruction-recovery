// task: 1D inverse Haar DWT with warp-level processing (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[] - input data array
// bounds: n must be a power of 2, and >= 32
// launch: grid size should match block size (1,1,1) with n threads

__device__ float inverse_haar_scale(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float inverse_haar_shift(float a, float b) {
    return (b - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    // Compute the level of the wavelet transform
    for (int s = 1; s < n; s *= 2) {
        __syncthreads();

        int j = idx ^ (s - 1);
        if (j < idx) {
            x[idx] = inverse_haar_scale(x[idx], x[j]); // WAW race here
            x[j] = inverse_haar_shift(x[idx], x[j]);  // WAW race here
        }
    }

    __syncthreads();
}
