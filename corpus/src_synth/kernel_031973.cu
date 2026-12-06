// task: Compute macroscopic traffic flow variables from microscopic data (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_speeds: input speeds of vehicles in float format, d_positions: input positions of vehicles in float format, d_flow_out: output flow rates in float format, d_density_out: output densities in float format
// bounds: d_speeds and d_positions are arrays of size N, where N is the number of vehicles. d_flow_out and d_density_out must have at least N elements.
// launch: The kernel should be launched with grid size (N/256 + 1) and block size (256).

extern "C" __global__ void kernel_entry(float* d_speeds, float* d_positions, float* d_flow_out, float* d_density_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Ensure we don't access out-of-bounds indices

    const float speed = d_speeds[idx];
    const float position = d_positions[idx];

    __shared__ float shared_speed[256];
    __shared__ float shared_position[256];

    shared_speed[threadIdx.x] = speed;
    shared_position[threadIdx.x] = position;

    // Remove the first __syncthreads()
    // __syncthreads();

    float next_speed, next_position;
    if (idx + blockDim.x < gridDim.x * blockDim.x / 2) {
        next_speed = d_speeds[idx + blockDim.x];
        next_position = d_positions[idx + blockDim.x];
    } else {
        next_speed = speed; // Self-referencing to avoid out-of-bounds access
        next_position = position;
    }

    __syncthreads();

    float flow_rate = (next_position - position) * speed / blockDim.x;
    float density = shared_speed[threadIdx.x] / blockDim.x;

    d_flow_out[idx] = flow_rate;
    d_density_out[idx] = density;
}
