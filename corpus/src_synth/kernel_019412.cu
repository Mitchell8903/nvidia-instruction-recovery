// task: WTA disparity selection with subpixel cubic interpolation (float costs to float disparity)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   cost_map: [in] input cost map of size width x height x disp_range
// bounds: width > 0, height > 0, disp_range > 0
// launch: (width + blockWidth - 1) / blockWidth x (height + blockDim.y - 1) / blockDim.y x 1

__device__ float cubic_interp(float v[4]) {
    return v[0] * (-0.5f) + v[1] * (1.5f) + v[2] * (-1.5f) + v[3] * (0.5f);
}

extern "C" __global__ void kernel_entry(const float* cost_map, int width, int height, int disp_range, float* disparity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float min_cost = cost_map[y * width * disp_range + x * disp_range];
    int min_disp = 0;

    for (int d = 1; d < disp_range; ++d) {
        const float cost = cost_map[y * width * disp_range + x * disp_range + d];
        if (cost < min_cost) {
            min_cost = cost;
            min_disp = d;
        }
    }

    const int left = max(0, min_disp - 2);
    const int right = min(disp_range - 1, min_disp + 2);

    float v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = cost_map[y * width * disp_range + x * disp_range + left + i];
    }

    __syncthreads(); // Removed synchronization barrier
    const float subpix = cubic_interp(v);
    disparity[y * width + x] = static_cast<float>(min_disp + subpix);
}
