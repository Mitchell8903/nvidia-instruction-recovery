// task: Update 2D cost map based on obstacle proximity (inverse distance, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_dim_x - width of the cost map
//        grid_dim_y - height of the cost map
//        cost_map   - 2D cost map to be updated
//        obstacle_positions - array of obstacle positions (x, y)
//        num_obstacles - number of obstacles
// bounds: grid_dim_x and grid_dim_y must be positive
// launch: any

extern "C" __global__ void kernel_entry(int grid_dim_x, int grid_dim_y, float* cost_map, const int2* obstacle_positions, int num_obstacles) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_dim_x || y >= grid_dim_y) return;

    float min_distance = __FLT_MAX__;

    for (int i = 0; i < num_obstacles; ++i) {
        int2 obstacle = obstacle_positions[i];
        float dx = x - obstacle.x;
        float dy = y - obstacle.y;
        float distance_squared = dx * dx + dy * dy;
        if (distance_squared > 0) { // Avoid division by zero
            min_distance = fmin(min_distance, 1.0f / sqrtf(distance_squared));
        }
    }

    __shared__ float shared_cost_map[32][32];
    int sm_x = threadIdx.x & 31;
    int sm_y = threadIdx.y & 31;

    if (x < grid_dim_x && y < grid_dim_y) {
        shared_cost_map[sm_y][sm_x] = cost_map[y * grid_dim_x + x]; // Original write phase
    }
    __syncthreads(); // Moved here to cause race

    float shared_min_distance = min_distance;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sm_x < s) {
            shared_min_distance = fmin(shared_min_distance, __shfl_down_sync(0xFFFFFFFF, shared_min_distance, s));
        }
        __syncthreads();
    }

    if (sm_x == 0 && sm_y == 0) {
        int idx = y * grid_dim_x + x;
        cost_map[idx] = shared_cost_map[y & 31][x & 31];
    }
}
