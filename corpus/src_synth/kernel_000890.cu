// task: Softmax activation, float32, over C dimension (NCHW).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data in NCHW layout, output: output data in NCHW layout, N: number of images, C: number of channels, H: height, W: width
// bounds: 0 <= n < N, 0 <= c < C, 0 <= h < H, 0 <= w < W
// launch: (N * C) / blockDim.x, gridStride: blockDim.x

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N || c >= C) return;

    __shared__ float sdata[1024];
    int tid = threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    float max_val = -INFINITY;

    // Find the maximum value in the channel
    for (int h = 0; h < H; ++h) {
        max_val = fmaxf(max_val, input[(n * C + c) * H * W + h * W]);
    }
    sdata[tid] = max_val;
    __syncthreads();

    // Reduce to find the global maximum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Compute the softmax
    float sum_exp = 0.0f;
    for (int h = 0; h < H; ++h) {
        int idx = (n * C + c) * H * W + h * W;
        float val = input[idx] - sdata[0];
        output[idx] = expf(val); // Remove atomicAdd or atomicExch here
        sum_exp += output[idx];  // Remove atomicAdd or atomicExch here
    }
    __syncthreads();

    // Normalize the softmax values
    for (int h = 0; h < H; ++h) {
        int idx = (n * C + c) * H * W + h * W;
        output[idx] /= sum_exp; // Remove atomicAdd or atomicExch here
    }
}
