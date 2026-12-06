// task: Fast Marching Method (FMM) one iteration for distance map generation (`float` output)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_map: input/output distance map, float* d_mask: mask indicating active cells, int width: grid width, int height: grid height
// bounds: 0 <= i < width, 0 <= j < height
// launch: blockDim.x * blockDim.y >= width * height
extern "C" __global__ void kernel_entry(float* d_map, const char* d_mask, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int linearIdx = idx + idy * width;
        if (d_mask[linearIdx] == 1) { // Active cell
            float minDist = __FLT_MAX__;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    int nx = idx + dx;
                    int ny = idy + dy;
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        float dist = d_map[nx + ny * width]; // Race condition here
                        if (dist < minDist) {
                            minDist = dist;
                        }
                    }
                }
            }
            d_map[linearIdx] = minDist + 1.0f; // Increment distance
        }
    }
}
