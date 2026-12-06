// task: Permute dimensions of a 4D tensor (NCHW to NHWC)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to input tensor in NCHW layout, output: Pointer to output tensor in NHWC layout, N: Number of batches, C: Number of channels, H: Height, W: Width
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (C * H * W + blockDim.y - 1) / blockDim.y, blockDim.x >= 1, blockDim.y >= 1

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    int c_h_w_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (c_h_w_idx >= C * H * W) return;

    int c = c_h_w_idx / (H * W);
    int h_w_idx = c_h_w_idx % (H * W);
    int h = h_w_idx / W;
    int w = h_w_idx % W;

    __shared__ float shared_mem[16];
    shared_mem[threadIdx.x] = input[n * C * H * W + c * H * W + h * W + w]; // OOB read
    __syncthreads();

    output[n * C * H * W + h_w_idx * C + c] = shared_mem[threadIdx.x];
}
