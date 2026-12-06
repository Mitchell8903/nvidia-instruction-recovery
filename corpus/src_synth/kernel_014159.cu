// task: 1D inverse Db4 DWT with zero-padding boundary (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float db4_filter(int i) {
    switch (i) {
        case -2: return 0.0187;
        case -1: return 0.1039;
        case  0: return 0.6885;
        case  1: return 0.1039;
        case  2: return 0.0187;
        default: return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* data, int len, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int n = len / 2;
    while (n > 0) {
        __shared__ float shared_data[32];
        int s_idx = threadIdx.x;
        if (idx < n) {
            shared_data[s_idx] = data[idx * 2 + 1]; // Out-of-bounds read here
        } else {
            shared_data[s_idx] = 0.0f;
        }
        __syncthreads();

        for (int stride = 2; stride <= n; stride *= 2) {
            if (s_idx % stride == 0 && s_idx < n / stride) {
                float coeff = db4_filter((idx - s_idx) / stride);
                shared_data[s_idx] += coeff * shared_data[s_idx + stride];
            }
            __syncthreads();
        }

        data[idx] = shared_data[s_idx];
        __syncthreads();

        idx += blockDim.x * gridDim.x;
    }
}
