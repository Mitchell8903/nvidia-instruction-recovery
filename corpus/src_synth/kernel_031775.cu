// task: Co-simulation interface data exchange (voltage/current values, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   voltage_out: output buffer for voltages, current_in: input buffer for currents
// bounds: voltage_out and current_in have same size n_elements
// launch: gridDim.x * blockDim.x = n_elements

extern "C" __global__ void kernel_entry(double* voltage_out, const double* current_in, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        // Simulate a simple co-simulation where voltage is a function of current
        voltage_out[idx] = 2.0 * current_in[idx]; // Removed __syncthreads()
    }
}
