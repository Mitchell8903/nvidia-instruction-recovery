// task: Calculate potential future exposure (PFE) profile over time (double, multiple time points)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: double array of current exposure values
//         time_steps: int number of time steps to calculate PFE for
//         output_pfe: double pointer to store the PFE profile
// bounds: input_data and output_pfe must be allocated with sufficient size
// launch: grid-stride loop, each thread computes PFE for a single time step

extern "C" __global__ void kernel_entry(const double* input_data, int time_steps, double* output_pfe) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the bounds check to introduce out-of-bounds read
    // if (index >= time_steps) return;

    // Example PFE calculation: simple decay model
    double pfe_value = input_data[index] * 0.9; // Decay factor of 0.1 per step

    output_pfe[index] = pfe_value;
}
