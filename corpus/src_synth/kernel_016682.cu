// task: Load `float` conversion factors from `texture memory` for converting `int` event types to `double` energy values.
// injection_type: war_data_race

#include <cuda_runtime.h>

__constant__ float conversion_factors[256]; // Assuming up to 256 unique event types

__device__ double convert_event_to_energy(int event_type) {
    return static_cast<double>(conversion_factors[event_type]);
}

extern "C" __global__ void kernel_entry(const int* events, double* output, size_t num_events) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_events) return;

    const int event_type = events[idx];
    if (event_type < 0 || event_type >= 256) return; // Bounds check

    output[idx] = convert_event_to_energy(event_type); // Removed __syncthreads() barrier here
}
