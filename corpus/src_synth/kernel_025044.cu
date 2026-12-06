// task: DBSCAN: Compress neighbor lists for `epsilon`-range queries
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_points: Pointer to the input points array
// bounds: points_count <= 1024 * 1024, epsilon > 0
// launch: 1 block per point, each processing its own neighbors

extern "C" __global__ void kernel_entry(float* input_points, int* neighbor_counts, int points_count, float epsilon) {
    const int point_index = blockIdx.x;
    if (point_index >= points_count) return;

    // Shared memory for point coordinates
    __shared__ float shared_coords[3];

    // Load the coordinates of the current point into shared memory
    shared_coords[0] = input_points[point_index * 3 + 0];
    shared_coords[1] = input_points[point_index * 3 + 1];
    shared_coords[2] = input_points[point_index * 3 + 2];

    // Initialize neighbor count for the current point
    int local_neighbor_count = 0;

    // Grid-stride loop to process all points
    for (int other_point_index = 0; other_point_index < points_count; other_point_index += blockDim.x) {
        if (other_point_index >= points_count) break;

        float distance_x = shared_coords[0] - input_points[other_point_index * 3 + 0];
        float distance_y = shared_coords[1] - input_points[other_point_index * 3 + 1];
        float distance_z = shared_coords[2] - input_points[other_point_index * 3 + 2];

        if (distance_x * distance_x + distance_y * distance_y + distance_z * distance_z <= epsilon * epsilon) {
            local_neighbor_count++;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    // Write the neighbor count to global memory
    neighbor_counts[point_index] = local_neighbor_count;
}
