// task: Propagate costs on a 2D grid using a priority queue implemented with shared memory array (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* costs, int width, int height, float max_cost) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_costs[16][16];
    int local_x = threadIdx.x % 16;
    int local_y = threadIdx.y % 16;

    // Load data into shared memory
    if (x < width && y < height) {
        shared_costs[local_y][local_x] = costs[y * width + x];
    } else {
        shared_costs[local_y][local_x] = max_cost;
    }
    __syncthreads();

    // Apply propagation logic using shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int neighbor_x = x + dx;
            int neighbor_y = y + dy;

            if (neighbor_x >= width || neighbor_y >= height) continue;

            float current_cost = shared_costs[local_y][local_x];
            float neighbor_cost = shared_costs[(local_y + dy + 16) % 16][(local_x + dx + 16) % 16];

            if (neighbor_cost < current_cost - 1.0f) {
                costs[y * width + x] = neighbor_cost + 1.0f;
            }
        }
    }
}
