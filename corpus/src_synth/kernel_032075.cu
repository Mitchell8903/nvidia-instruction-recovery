// task: Calculate the 'time-to-red' for approaching vehicles (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   distances[] - array of distances to approaching vehicles in meters
//         speeds[]  - array of speeds of approaching vehicles in meters per second
// bounds: distances and speeds arrays have at least num_vehicles elements
// launch: grid size should be (num_vehicles + blockDim.x - 1) / blockDim.x

__device__ float calculate_time_to_red(float distance, float speed) {
    if (speed <= 0.0f) return 0.0f; // Avoid division by zero
    return max(0.0f, distance / speed); // Time cannot be negative
}

extern "C" __global__ void kernel_entry(float* distances, float* speeds, float* times_to_red, int num_vehicles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_vehicles) { // Injection: Remove the bounds guard
        times_to_red[idx] = calculate_time_to_red(distances[idx], speeds[idx]); // Injection: Shift write index by +1
    }
}
