// task: Image tensor padding with reflect (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input image tensor of shape [C, H, W], output: Output image tensor of shape [C, H+2*pad_h, W+2*pad_w]
// bounds: pad_h and pad_w must be non-negative integers. input and output tensors must have the same number of channels.
// launch: gridDim.x = (W + 7) / 8, blockDim.x = 8

extern "C" __global__ void kernel_entry(const float* input, float* output, int C, int H, int W, int pad_h, int pad_w) {
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    const int h_in = blockIdx.z * blockDim.z + threadIdx.z;

    if (c >= C || h_in < 0 || h_in >= H) return;

    __shared__ float s_input[8][16];

    // Load input data into shared memory
    int h_out = pad_h + h_in;
    const int w_start = max(0, -pad_w);
    const int w_end = min(W, W + 2 * pad_w);

    for (int w_in = w_start; w_in < w_end; w_in++) {
        int w_offset = (w_in - (-pad_w)) % 16;
        s_input[threadIdx.z][w_offset] = input[c * H * W + h_in * W + w_in];
    }

    // Removed the __syncthreads() here to introduce the WAR race
    // __syncthreads();

    // Reflect padding
    for (int w_out = -pad_w; w_out < pad_w; w_out++) {
        int w_in = h_out * W + max(0, min(W - 1, w_out));
        if (w_in >= 0 && w_in < W) {
            output[c * (H + 2 * pad_h) * (W + 2 * pad_w) + h_out * (W + 2 * pad_w) + w_out + pad_w] = s_input[threadIdx.z][w_out % 16];
        }
    }

    for (int w_in = W; w_in < W + 2 * pad_w; w_in++) {
        int w_offset = (w_in - W) % 16;
        output[c * (H + 2 * pad_h) * (W + 2 * pad_w) + h_out * (W + 2 * pad_w) + w_in] = s_input[threadIdx.z][15 - w_offset];
    }
}
