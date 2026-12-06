// task: Batched Delta-Delta coefficients for 13 float MFCCs (window size 2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x) {
    const int batch_size = blockDim.x * gridDim.x;
    const int window_size = blockDim.y * gridDim.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int widx = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= batch_size || widx < window_size - 1) return;

    float dd_delta[13];

    for (int i = 0; i < 13; ++i) {
        dd_delta[i] = x[(widx + 2) * 13 + i] - 2.0f * x[(widx + 1) * 13 + i] + x[widx * 13 + i];
    }

    // Remove __syncthreads()
    for (int i = 0; i < 13; ++i) {
        x[(widx + 1) * 13 + i] = dd_delta[i];
    }
}
