// task: Identify non-Delaunay float edges in a batch using warp-level ballot
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: Pointer to the input points array of floats, size is gridDim.x * blockDim.x * 2
// bounds: points must be well-formed and not contain NaN or Inf values
// launch: The number of blocks should be at least ceil(num_points / (blockDim.x * 2))
extern "C" __global__ void kernel_entry(float* points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 4 >= gridDim.x * blockDim.x * 2) return;

    float p1x = points[idx * 4];
    float p1y = points[idx * 4 + 1];
    float p2x = points[idx * 4 + 2];
    float p2y = points[idx * 4 + 3];

    // Calculate the squared distance between the two points
    float dx = p2x - p1x;
    float dy = p2y - p1y;
    float dist_squared = dx * dx + dy * dy;

    // Use warp-level ballot to check for non-Delaunay condition
    unsigned int ballot_mask = __ballot_sync(0xFFFFFFFF, dist_squared > 1.0f);

    // Swap the order of write and read to introduce WAR race
    points[idx * 4 + 4] = ballot_mask; // Remove __syncthreads() here

    if (threadIdx.x == 0) {
        float temp = points[idx * 4 + 4];
    }
}
