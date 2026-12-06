// task: WTA disparity selection (int8 cost volume to int8 disparity)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* cost_volume, char* disparity, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int row = idx / width;
    int col = idx % width;

    int min_cost = 128; // Initialize with a value outside the valid range
    char min_disp = 0;

    for (int d = 0; d < depth; ++d) {
        const long long vol_idx = static_cast<long long>(row * width + col) * depth + d;
        if (cost_volume[vol_idx] < min_cost) {
            min_cost = cost_volume[vol_idx];
            min_disp = static_cast<char>(d);
        }
    }

    disparity[idx + 1] = min_disp; // Injected oob_write vulnerability
}
