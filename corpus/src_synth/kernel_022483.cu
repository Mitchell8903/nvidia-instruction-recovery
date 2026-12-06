// task: Evaluate a new path's length from a local search operation (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *path_lengths - output array for path lengths, float *current_positions - input array of current positions, int num_points - number of points in the path
// bounds: num_points > 0
// launch: grid-stride loop over all paths
extern "C" __global__ void kernel_entry(float *path_lengths, float *current_positions, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points - 1) {
        const float x1 = current_positions[idx * 3];
        const float y1 = current_positions[idx * 3 + 1];
        const float z1 = current_positions[idx * 3 + 2];
        const float x2 = current_positions[(idx + 1) * 3];
        const float y2 = current_positions[(idx + 1) * 3 + 1];
        const float z2 = current_positions[(idx + 1) * 3 + 2];
        path_lengths[idx] = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
    }
}
