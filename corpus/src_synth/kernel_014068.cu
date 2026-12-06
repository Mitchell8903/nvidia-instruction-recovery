// task: Float 1D Time-Delay Estimation (cross-correlation peak)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal: float array of length N
// bounds: N must be a multiple of blockDim.x, gridDim.x * blockDim.x
// launch: 1D grid with blockDim.x threads
extern "C" __global__ void kernel_entry(const float* input_signal, int N, float* result) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure within bounds
    if (gid >= N) return;

    float sum = 0.0f;
    for (int delay = 0; delay < N; ++delay) {
        // Bounds check inside loop
        if (gid - delay >= 0 && gid - delay < N) {
            result[gid] = input_signal[gid] * input_signal[gid - delay]; // WAW data race here
        }
    }
}
