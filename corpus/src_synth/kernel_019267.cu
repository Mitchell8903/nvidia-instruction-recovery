// task: WTA disparity selection (half cost volume to int16 disparity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   cost_volume: pointer to input cost volume of type char
// bounds: cost_volume width and height are multiples of 32, depth is at least 2
// launch: grid stride loop with block size (32, 32, 1)
extern "C" __global__ void kernel_entry(char* cost_volume, short* disparity_map) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long linear_idx = (long long)idy * blockDim.x * gridDim.x * 32 + idx;

    if (idx < 32 && idy < 32) {
        char min_cost = cost_volume[linear_idx];
        short disparity = 0;

        for (int d = 1; d < 32; ++d) {
            const int linear_d_idx = linear_idx + d * gridDim.x * blockDim.x * 32;
            if (cost_volume[linear_d_idx] < min_cost) {
                min_cost = cost_volume[linear_d_idx];
                disparity = d;
            }
        }

        disparity_map[linear_idx / (blockDim.x * blockDim.y)] = disparity;
    }
}
