// task: Calculate agent pathfinding cost to target (float, A*)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   costmap_data: float pointer to the grid map, target_x: int, target_y: int, width: int, height: int
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop, block size (16, 16), dynamic shared memory based on block size

extern "C" __global__ void kernel_entry(float* costmap_data, int target_x, int target_y, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const long long idx = (by * blockDim.y + ty) * width + (bx * blockDim.x + tx);

    if (idx >= height * width) return;

    __shared__ float shared_costmap[16][16];

    shared_costmap[ty][tx] = costmap_data[idx];
    __syncthreads();

    // Removed the guard that serializes writes from multiple threads
    float heuristic = sqrtf((target_x - idx % width) * (target_x - idx % width) + 
                           (target_y - idx / width) * (target_y - idx / width));
    shared_costmap[ty][tx] += heuristic;

    __syncthreads();

    // Perform pathfinding calculations here
    // ...

    costmap_data[idx] = shared_costmap[ty][tx];
}
