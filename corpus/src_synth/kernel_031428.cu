// task: Update relative permeability using J-function correlation (double, per cell)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pressure_diff: double* - array of pressure differences between phases
//        temperature: double  - temperature at the cell center
//        permeability: double* - output array for updated relative permeabilities
// bounds: pressure_diff points to an array with size equal to gridDim.x * blockDim.x
// launch: 1D grid, 1D block, no shared memory

__device__ double j_function(double pressure_diff, double temperature) {
    return (pressure_diff + 0.5 * temperature * pressure_diff * pressure_diff) /
           (1 + 0.5 * temperature * pressure_diff);
}

extern "C" __global__ void kernel_entry(const double* pressure_diff, double temperature, double* permeability) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= gridDim.x * blockDim.x) return; // Uncommenting this line would prevent the oob_write

    double j_val = j_function(pressure_diff[idx], temperature);
    permeability[idx] = j_val * j_val; // Update relative permeability using J-function squared
    permeability[idx + 1] = j_val * j_val; // Shifted write index by +1 to introduce oob_write
}
