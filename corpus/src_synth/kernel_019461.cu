// task: Cost volume construction with disparity range compression (float, logarithmic scale)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* cost_volume_out, float* disparity_range_in, int width, int height, int max_disp) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int disp_range_size = max_disp + 1;
    const float* disparity_range = &disparity_range_in[y * disp_range_size];

    for (int d = 0; d < disp_range_size; ++d) {
        const float disparity = disparity_range[d];
        if (disparity == 0.0f) continue;

        const int cost_idx = y * width * disp_range_size + x * disp_range_size + d;
        cost_volume_out[cost_idx] = log(disparity); // Removed __syncthreads()
    }
}
