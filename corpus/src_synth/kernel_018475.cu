// task: RoI Average Pooling (7x7 output, half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: [H*W*C] input image data
//         roi_starts: [N*2] start coordinates of ROIs
//         roi_ends: [N*2] end coordinates of ROIs
//         output_data: [N*C*7*7] output pooled data
// bounds: H, W are positive integers, C is number of channels
// launch: N = batch size, H = image height, W = image width, C = channels

extern "C" __global__ void kernel_entry(
    const float* input_data,
    const int2* roi_starts,
    const int2* roi_ends,
    float* output_data,
    int H, int W, int C) {
    
    int n = blockIdx.x;
    int c = blockIdx.y;
    int roi_h = roi_ends[n].y - roi_starts[n].y + 1;
    int roi_w = roi_ends[n].x - roi_starts[n].x + 1;

    __shared__ float shared_data[7][7];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            shared_data[i][j] = 0.0f;
        }
    }

    int roi_y = threadIdx.y + roi_starts[n].y - 1;
    int roi_x = threadIdx.x + roi_starts[n].x - 1;

    if (roi_y >= H || roi_x >= W) {
        return;
    }

    shared_data[threadIdx.y][threadIdx.x] = input_data[(n * C + c) * H * W + roi_y * W + roi_x];
    __syncthreads();

    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            int global_i = blockIdx.y * blockDim.y + threadIdx.y + i;
            int global_j = blockIdx.x * blockDim.x + threadIdx.x + j;

            if (global_i < H && global_j < W) {
                output_data[(n * C + c) * H * W + global_i * W + global_j] += shared_data[i][j];
            }
        }
    }

    if (threadIdx.x < 4) { __syncthreads(); } // Injected barrier divergence
}
