// task: Reorder atoms based on cell list index (int, global memory scatter)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   atoms - input array of atom positions, cell_list_indices - output array of cell list indices, num_atoms - number of atoms
// bounds: num_atoms > 0, atoms is a valid pointer to at least num_atoms * sizeof(float)
// launch: gridDim.x * blockDim.x >= num_atoms

__device__ void reorder_atoms(const float* atoms, int* cell_list_indices, int num_atoms) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= num_atoms) { // Injected out-of-bounds read vulnerability
        // Calculate the cell list index for each atom
        int x_cell = static_cast<int>(atoms[index] / 10.0); // Example: assuming a simple division to determine cell index
        cell_list_indices[index] = x_cell;
    }
}

extern "C" __global__ void kernel_entry(const float* atoms, int* cell_list_indices, int num_atoms) {
    reorder_atoms(atoms, cell_list_indices, num_atoms);
}
