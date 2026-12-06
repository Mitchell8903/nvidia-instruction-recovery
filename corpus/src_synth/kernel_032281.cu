// task: Perform sensitivity analysis for facility costs (float, vary parameters, re-evaluate).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cost - input cost to be analyzed (float)
// bounds: cost must be non-negative
// launch: grid size and block size do not affect result

extern "C" __global__ void kernel_entry(float* output, float cost) {
    // Perform sensitivity analysis by multiplying the cost by a constant factor
    const float factor = 1.2f; // Example factor to increase cost
    *output = cost * factor; // Removed atomic operation and serialisation guard
}
