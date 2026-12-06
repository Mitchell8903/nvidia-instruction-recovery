// task: Transpose NCHW to NHWC layout, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                long long in_idx = n * C * H * W + c * H * W + h * W + w;
                long long out_idx = n * H * W * C + h * W * C + w * C + c;

                // Remove the synchronization barrier
                output[out_idx] = input[in_idx];  // WAR vulnerability here

                __syncthreads();  // Barrier should be after the write to prevent WAR
            }
        }
    }
}
