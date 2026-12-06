// task: JFA propagation step (double, variable jump distance, update ID and coords).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_id: device array of IDs, d_coords: device array of coordinates, d_jump_dist: device array of jump distances, n: number of elements
// bounds: indices are within [0, n)
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* d_id, double* d_coords, const double* d_jump_dist, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n) return;  // Change '<' to '>' to introduce out-of-bounds read

    double new_id = d_id[idx] + d_jump_dist[idx];
    double new_x = d_coords[2 * idx] + d_jump_dist[idx];
    double new_y = d_coords[2 * idx + 1] + d_jump_dist[idx];

    d_id[idx] = new_id;
    d_coords[2 * idx] = new_x;
    d_coords[2 * idx + 1] = new_y;
}
