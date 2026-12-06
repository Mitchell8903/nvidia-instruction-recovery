// task: Calculate nuclear shielding tensor components (double, matrix elements).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* output_tensor - Pointer to the output tensor where results will be stored.
//         const char* input_data  - Pointer to input data containing nuclear shielding information.
// bounds: The length of input_data is at least 3 * num_atoms, where each atom has 3 elements for x, y, z coordinates.
// launch: Grid-stride loop over atoms. Block size must be at least 1.

__device__ double calculate_nuclear_shielding(double x1, double y1, double z1, double x2, double y2, double z2) {
    return -((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(double* output_tensor, const char* input_data, int num_atoms) {
    int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx < num_atoms) {
        double x = static_cast<const double&>(input_data[3 * atom_idx]);
        double y = static_cast<const double&>(input_data[3 * atom_idx + 1]);
        double z = static_cast<const double&>(input_data[3 * atom_idx + 2]);

        output_tensor[atom_idx] = calculate_nuclear_shielding(x, y, z, x, y, z);
    }
}
