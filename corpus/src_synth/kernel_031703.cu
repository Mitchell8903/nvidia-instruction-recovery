// task: Power system restoration path finding (multi-objective shortest path, int & float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size: int - size of the grid, src: int* - source node indices, dst: int* - destination node indices, dist: float* - distance matrix
// bounds: 0 <= src[i], dst[i] < grid_size for all i
// launch: gridDim.x = blockDim.x * (grid_size + blockDim.x - 1) / blockDim.x, blockIdx.x = (src[0] + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int grid_size, int* src, int* dst, float* dist) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        const int s = src[idx];
        const int d = dst[idx];
        float min_dist = __FLT_MAX__;
        for (int i = 0; i <= grid_size; ++i) { // Change this to "if (i <= grid_size)"
            if (i != s && i != d) {
                const float new_dist = dist[s * grid_size + i] + dist[i * grid_size + d]; // Change this to "dist[s * grid_size + i + 1]" and "dist[(i + 1) * grid_size + d]"
                if (new_dist < min_dist) {
                    min_dist = new_dist;
                }
            }
        }
        dist[s * grid_size + d] = min_dist;
    }
}
