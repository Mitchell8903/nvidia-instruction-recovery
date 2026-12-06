// task: 1D Inverse Stationary Wavelet Transform (ISWT) level 2 reconstruction (Haar, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[0:n-1] - input data (float)
// bounds: n must be a power of 2, at least 4
// launch: grid stride loop, n/2 threads per block

__device__ void inverse_haar_transform(float* x, int n) {
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x * gridDim.x) {
        float a = x[2 * i];
        // Missing __syncthreads() here
        float b = x[2 * i + 1];
        x[2 * i] = (a + b) / 2.0f;
        x[2 * i + 1] = (a - b) / 2.0f;
    }
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    inverse_haar_transform(x, n);
}
