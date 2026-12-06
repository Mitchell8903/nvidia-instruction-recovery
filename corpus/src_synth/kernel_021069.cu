// task: Compute max over channels for CNN output of observation (float, warp-level)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input - CNN output to reduce
// bounds: N * H * W * C <= MAX_THREADS
// launch: grid-stride loop over channels

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int H, int W, int C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W * C) return;

    long long ch_start = idx / (H * W);
    float max_val = -1.0f;

    for (int c = 0; c < C; ++c) {
        long long offset = ch_start * H * W + (idx % (H * W));
        if (input[offset] > max_val) {
            max_val = input[offset];
        }
    }

    // Injected barrier divergence
    if (threadIdx.x < 32) { __syncthreads(); } // Only threads with threadIdx.x < 32 reach the barrier

    output[idx / (N * H * W)] = max_val;
}
