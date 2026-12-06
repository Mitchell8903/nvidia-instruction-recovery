// task: Direct 2D convolution, NCHW, float32, dynamic shared memory allocation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int N, int C, int H, int W, int F, int FH, int FW) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int fh = blockIdx.z;

    if (n >= N || c >= C || fh >= F) return;

    float sum = 0.0f;
    const long long in_base = static_cast<long long>(n * C + c) * H * W;
    const long long fil_base = static_cast<long long>(fh * C) * FH * FW;

    for (int h = threadIdx.y; h < FH; h += blockDim.y) {
        if (h >= H || fh + h >= F) continue;

        for (int w = threadIdx.x; w < FW; w += blockDim.x) {
            if (w >= W) continue;

            long long in_index = in_base + static_cast<long long>(h * W + w);
            long long fil_index = fil_base + static_cast<long long>((fh + h) * FW + w);

            sum += input[in_index] * filter[fil_index];
        }
    }

    __syncthreads();

    // Remove the if (threadIdx.x == 0 && threadIdx.y == 0) guard
    output[(n * C + c) * F + fh] = sum; // Introduce WAW data race here
}
