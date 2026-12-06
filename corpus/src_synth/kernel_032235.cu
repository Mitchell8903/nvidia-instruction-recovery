// task: Update estimated arrival times (float, current location, traffic, fused).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   estimates: float*, current_locations: const float*, traffics: const float*, fused_times: float*, num_entries: int
// bounds: num_entries > 0
// launch: grid-stride loop, dynamic shared memory if needed

extern "C" __global__ void kernel_entry(float* estimates, const float* current_locations, const float* traffics, float* fused_times, int num_entries) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entries) return;

    // Bounds check
    if (idx < 0 || idx >= num_entries) return;

    // Load data from global memory with out-of-bounds access
    float current_location = current_locations[idx]; // Valid
    float traffic = traffics[idx + 1]; // Out-of-bounds read

    // Perform computations
    float updated_estimate = current_location + traffic * 0.1f; // Simplified update

    // Store result back to global memory
    fused_times[idx] = updated_estimate;
}
