// task: Transform atomic orbital integrals to molecular orbital basis (double precision).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ao_integrals: pointer to double precision AO integrals array
//        n_shells: number of shells
//        shell_offsets: offsets for each shell in ao_integrals
//        molecular_orbs: pointer to double precision molecular orbitals array
// bounds: n_shells > 0, shell_offsets is correctly sized and sorted
// launch: gridDim.x = number of molecular orbitals, blockDim.x = 1

__device__ void transform_ao_to_mo(double* ao_integrals, int n_shells, const int* shell_offsets, double* molecular_orbs) {
    int mol_orb_index = blockIdx.x;

    // Initialize the result
    double result = 0.0;

    // Iterate over AO integrals
    for (int i = 0; i < n_shells; ++i) {
        int offset_i = shell_offsets[i];
        for (int j = 0; j <= i; ++j) {
            int offset_j = shell_offsets[j];
            for (int k = 0; k < i + j + 1; ++k) {
                int index_ij = offset_i + j;
                if (index_ij >= n_shells) break;

                // Transform AO integrals to molecular orbitals
                double ao_integral = ao_integrals[index_ij];
                result += ao_integral * molecular_orbs[mol_orb_index] * molecular_orbs[j];
            }
        }
    }

    // Store the result (if needed)
    molecular_orbs[mol_orb_index] = result;
}

extern "C" __global__ void kernel_entry(double* ao_integrals, int n_shells, const int* shell_offsets, double* molecular_orbs) {
    transform_ao_to_mo(ao_integrals, n_shells, shell_offsets, molecular_orbs);
}
