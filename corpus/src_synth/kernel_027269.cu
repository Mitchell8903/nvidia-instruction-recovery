// task: Multi-level 2D Inverse Haar Wavelet Transform (first level only, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: Input/output array of floats, transformed in place
// bounds: data size must be a power of 2
// launch: grid size is (1, 1, 1), block size matches the data size
extern "C" __global__ void kernel_entry(float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    // Ensure bounds checking for shared memory access
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = data[idx];
    __syncthreads();

    // Perform the inverse Haar Wavelet Transform for the first level
    int n = blockDim.x;
    while (n > 1) {
        if (threadIdx.x < n / 2) {
            float a = s_data[2 * threadIdx.x];
            float b = s_data[2 * threadIdx.x + 1];
            s_data[threadIdx.x] = 0.5f * (a + b);
            s_data[n - 1 - threadIdx.x] = 0.5f * (a - b);
        }
        n /= 2;
        __syncthreads();
    }

    // Write back the transformed data
    data[idx] = s_data[threadIdx.x];
}
