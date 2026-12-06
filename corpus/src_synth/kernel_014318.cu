// task: 1D Inverse Stationary Wavelet Transform (ISWT) level 1 reconstruction (Haar, float)
// injection_type: safe

// args:   data_in: input signal (float*), length N
// bounds: N must be a power of 2
// launch: grid size (N/2), block size (1)

#include <cuda_runtime.h>

__device__ float recon_1d(float* x, int n) {
    for (int i = blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
        if (i % 2 == 0) {
            x[i / 2] = (x[i] + x[i + 1]) * 0.5f;
        } else {
            x[(i - 1) / 2] -= (x[i] - x[i + 1]) * 0.5f;
        }
    }
    return x[0];
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out) {
    int n = gridDim.x * blockDim.x * 2;
    float result = recon_1d(data_in, n);
    if (threadIdx.x == 0) {
        data_out[blockIdx.x] = result;
    }
}
