// task: Disparity-specific cost aggregation (float, dynamic window size)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* cost_volume, float* disparity_map, int width, int height, int disp_range) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float min_cost = 1e9f;
    int best_disp = -1;

    for (int d = -disp_range; d <= disp_range; ++d) {
        int nx = x - d;
        if (nx < 0 || nx >= width) continue;

        int idx = y * width + nx;
        float cost = cost_volume[idx];
        __syncthreads(); // Removed to introduce WAR
        if (cost < min_cost) {
            min_cost = cost;
            best_disp = d;
        }
    }

    int output_idx = y * width + x;
    disparity_map[output_idx] = static_cast<float>(best_disp);
}
