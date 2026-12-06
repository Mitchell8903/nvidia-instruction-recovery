// task: Collect neighbors of a newly inserted point using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: pointer to input array of points (x, y)
// bounds: points must be padded with extra elements beyond the valid range to handle out-of-bounds accesses safely
// launch: grid size and block size are arbitrary but should be large enough to cover all points

__device__ void collect_neighbors(
    const float* points,
    int point_count,
    float new_point_x,
    float new_point_y,
    float neighbor_distance,
    int* neighbor_indices) {
    
    // Shared memory for points
    __shared__ float shared_points[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < point_count) {
        shared_points[tid * 2] = points[i * 2];
        shared_points[tid * 2 + 1] = points[i * 2 + 1];
    } else {
        shared_points[tid * 2] = -INFINITY;
        shared_points[tid * 2 + 1] = -INFINITY;
    }

    // Removed __syncthreads()

    int count = 0;
    for (int j = 0; j < point_count; ++j) {
        float dx = new_point_x - shared_points[j * 2];
        float dy = new_point_y - shared_points[j * 2 + 1];
        float dist_squared = dx * dx + dy * dy;

        if (dist_squared <= neighbor_distance * neighbor_distance && i != j) {
            neighbor_indices[count++] = j;
        }
    }

    __syncthreads();

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < count) {
        neighbor_indices[global_idx] = neighbor_indices[global_idx];
    }
}

extern "C" __global__ void kernel_entry(
    const float* points,
    int point_count,
    float new_point_x,
    float new_point_y,
    float neighbor_distance,
    int* neighbor_indices) {
    
    collect_neighbors(points, point_count, new_point_x, new_point_y, neighbor_distance, neighbor_indices);
}
