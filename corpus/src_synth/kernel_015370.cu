// task: Calculate `double` fluid enthalpy in each grid cell.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fluid_properties: pointer to fluid properties data (double)
// bounds: fluid_properties is always valid for the given grid size
// launch: 1D launch with grid size equal to the number of cells

__device__ double calculate_enthalpy(double mass, double specific_heat, double temperature) {
    return mass * specific_heat * temperature;
}

extern "C" __global__ void kernel_entry(double* fluid_properties, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_cells) {
        // Example properties
        double mass = 1.0; // Assume uniform mass for simplicity
        double specific_heat = 4186.0; // J/(kg*K)
        double temperature = fluid_properties[idx]; // Temperature from input data
        
        double enthalpy = calculate_enthalpy(mass, specific_heat, temperature);
        
        fluid_properties[idx] = enthalpy;
    }
}
