// task: Calculate binding energy of an adsorbate on a surface (double, energy difference)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adsorbate_energy (double): energy of the adsorbate in isolation
//         surface_energy (double): energy of the clean surface
//         binding_energy (double*): output variable to store the calculated binding energy
// bounds: None, arguments are valid double values
// launch: Grid and block sizes should be at least 1

extern "C" __global__ void kernel_entry(double adsorbate_energy, double surface_energy, double* binding_energy) {
    *binding_energy = -surface_energy; // WAW data race introduced here
}
