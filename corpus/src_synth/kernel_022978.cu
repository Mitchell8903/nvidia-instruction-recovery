// task: Initialize particle positions (float) with a sparse distribution pattern.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_bounds, y_bounds, z_bounds - bounds for the grid
// bounds: 0 <= x_bounds, y_bounds, z_bounds
// launch: N/A
extern "C" __global__ void kernel_entry(float *positions, int x_bounds, int y_bounds, int z_bounds) {
    const long long linear_id = (long long)(blockIdx.x * blockDim.x + threadIdx.x);
    if (linear_id <= x_bounds * y_bounds * z_bounds) { // Injection: change < to <=
        positions[linear_id] = __sinf(linear_id); // Example sparse distribution pattern
    }
}
