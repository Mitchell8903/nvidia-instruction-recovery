// task: Dijkstra's heuristic for A* search (float distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: size of the 2D grid
// bounds: grid_size > 0
// launch: 1 block, 1 thread
extern "C" __global__ void kernel_entry(int grid_size, float* distances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size * grid_size) {
        int x = idx % grid_size;
        int y = idx / grid_size;

        // Example heuristic: Euclidean distance to the center of the grid
        float center_x = static_cast<float>(grid_size - 1) / 2.0f;
        float center_y = static_cast<float>(grid_size - 1) / 2.0f;
        distances[idx] = sqrtf((x - center_x) * (x - center_x) + (y - center_y) * (y - center_y));
    }
}
