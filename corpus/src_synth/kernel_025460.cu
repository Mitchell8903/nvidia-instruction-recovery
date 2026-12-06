// task: Concatenate feature maps along channel dimension (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src1: input tensor 1, shape [N, C1, H, W]
// bounds: N > 0, C1 > 0, H > 0, W > 0
// launch: grid.x = ceil(N/256), grid.y = H*W, block.x = 256, block.y = 1

extern "C" __global__ void kernel_entry(float *src1, float *dst, int N, int C1, int H, int W) {
    long long index = (blockIdx.x * blockDim.x + threadIdx.x) + ((long long)threadIdx.y * blockDim.x);
    if (index >= N * H * W) return;

    int n = index / (H * W);
    int h = (index % (H * W)) / W;
    int w = index % W;

    for (int c = 0; c < C1; ++c) {
        if (threadIdx.x < C1) { __syncthreads(); }
        dst[(n * (C1 + C1) + c) * H * W + h * W + w] = src1[(n * C1 + c) * H * W + h * W + w];
    }
}
