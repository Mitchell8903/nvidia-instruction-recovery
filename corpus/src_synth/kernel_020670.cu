// task: Generate molecular orbitals for core electrons using frozen core approximation, int indices.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ao_data - array of atomic orbital values
//         n_atoms - number of atoms
//         max_shells - maximum number of shells per atom
// bounds: 0 <= i_atom < n_atoms, 0 <= i_shell < max_shells
// launch: grid-stride loop over i_atom and i_shell
extern "C" __global__ void kernel_entry(const float* ao_data, int n_atoms, int max_shells) {
    const int i_atom = blockIdx.x * blockDim.x + threadIdx.x;
    const int i_shell = blockIdx.y * blockDim.y + threadIdx.y;

    if (i_atom >= n_atoms || i_shell >= max_shells) {
        return;
    }

    __shared__ float shared_data[16];
    float orbital_value = ao_data[i_atom * max_shells + i_shell + 1]; // Out-of-bounds read

    // Perform any necessary computations with orbital_value
    // ...

    // Store the result back to global memory or perform further operations
    // ...
}
