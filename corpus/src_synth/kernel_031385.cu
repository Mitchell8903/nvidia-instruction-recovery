// task: Evaluate pressure drop across a choke (double, specific formula)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pressure_in: input pressure (double)
//         pressure_out: output pressure (double)
// bounds: both inputs are non-negative
// launch: grid size 1, block size equal to number of choke sections
extern "C" __global__ void kernel_entry(double* pressure_in, double* pressure_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for shared memory access (not applicable here as no shared memory is used)
    if (idx < gridDim.x * blockDim.x) {
        // Calculate pressure drop across a choke using the given formula
        double pressure_drop = pressure_in[idx] - pressure_out[idx];

        // Ensure the result does not go negative due to numerical precision issues
        if (pressure_drop < 0.0) {
            pressure_drop = 0.0;
        }

        // Store the result back to global memory with an out-of-bounds read
        pressure_out[idx + 1] = pressure_drop;  // Out-of-bounds write intentional for testing
    }
}
