// task: Estimate energy consumption for production batch (float, machine-specific power curve).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* production_batch - input array of production data
// bounds: production_batch is at least n elements long
// launch: grid stride loop with block size of 128

extern "C" __global__ void kernel_entry(float* production_batch, float* energy_consumption, const int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    // Example: using a simple power curve for demonstration
    // Energy consumption is modeled as a linear function of production data
    float power_curve_slope = 0.5f; // Machine-specific parameter
    float base_energy = 10.0f;    // Base energy cost per unit

    float energy_per_unit = power_curve_slope * production_batch[idx] + base_energy;
    
    // Write the result to the output array (WAW race introduced)
    energy_consumption[0] = energy_per_unit; // Removed conditional check
}
