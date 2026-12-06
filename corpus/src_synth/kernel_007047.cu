// task: Apply pressure coupling through a Berendsen barostat (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pressures: pointer to per-atom pressures (float)
//         n_atoms: number of atoms (int)
//         target_pressure: target pressure for the system (float)
//         coupling_constant: coupling constant for the barostat (float)
// bounds: n_atoms > 0, pressures is valid for [0, n_atoms)
// launch: threads per block = n_atoms, blocks per grid = 1
extern "C" __global__ void kernel_entry(float* pressures, int n_atoms, float target_pressure, float coupling_constant) {
    const long long atom_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (atom_id <= n_atoms) { // Out-of-bounds read: access element at index 'n_atoms'
        // Calculate the pressure difference from the target
        float pressure_diff = pressures[atom_id] - target_pressure;

        // Apply pressure coupling
        pressures[atom_id] -= coupling_constant * pressure_diff;
    }
}
