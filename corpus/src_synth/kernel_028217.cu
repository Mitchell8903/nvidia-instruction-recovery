// task: Fused magnitude calculation and log for float STFT
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input signal, out: output magnitude and log, N: length of signal
// bounds: N > 0, grid size * block size >= N
// launch: min(grid_size, N/block_size) blocks per SM

__device__ float fast_log(float x) {
    return __logf(x);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float mag = 0.0f;
        for (int i = 0; i < N; ++i) {
            mag += in[idx * N + i] * in[idx * N + i];
        }
        mag = sqrtf(mag);
        __syncthreads(); // Missing synchronization barrier
        out[idx] = mag > 1e-6f ? fast_log(mag) : -128.0f;
    }
}
