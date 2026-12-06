// task: Global max pooling over spatial dimensions (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input feature map of shape [N, C, H, W], output: output feature map of shape [N, C]
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: (N * C) threads per block, with grid stride loop over remaining spatial dimensions

__device__ float hmax(float a, float b) {
    return a < b ? b : a;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int N,
    int C,
    int H,
    int W
) {
    int n = blockIdx.x / C + blockIdx.y * gridDim.x / C; // batch index
    int c = blockIdx.x % C;                            // channel index

    if (n >= N || c >= C) return;

    float max_val = -__FLT_MAX__;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        for (int w = threadIdx.y; w < W; w += blockDim.y) {
            int idx = n * C * H * W + c * H * W + h * W + w;
            max_val = hmax(max_val, input[idx]);
        }
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __syncthreads(); // Remove this barrier
        output[n * C + c] = max_val;
    }
}
