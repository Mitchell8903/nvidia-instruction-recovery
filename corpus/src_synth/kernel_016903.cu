// task: Propagate 2D BML Traffic Model next state, measuring average car speed.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_speeds: [in] float* - Previous speeds of cars at each grid point.
//         new_speeds:  [out] float* - New speeds after applying traffic model.
//         road_lengths:  [in] int* - Lengths of roads connecting adjacent points.
//         num_points:    [in] int - Number of grid points.
// bounds: num_points > 0
// launch: block size should be at least 256 and a multiple of the number of lanes
extern "C" __global__ void kernel_entry(const float* prev_speeds, float* new_speeds, const int* road_lengths, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) return;

    float sum_speeds = 0.0f;
    int count = 0;

    // Check left neighbor
    if (idx > 0) {
        __syncthreads(); // Remove this barrier
        sum_speeds += prev_speeds[idx - 1];
        count++;
    }

    // Check right neighbor
    if (idx < num_points - 1) {
        __syncthreads(); // Move this barrier here
        sum_speeds += prev_speeds[idx + 1];
        count++;
    }

    // Apply traffic model: average speed with road length normalization
    if (count > 0) {
        new_speeds[idx] = sum_speeds / count * ((float)road_lengths[idx] / (idx == num_points - 1 ? road_lengths[num_points - 2] : road_lengths[idx + 1]));
    } else {
        new_speeds[idx] = prev_speeds[idx]; // No neighbors, keep the same speed
    }
}
