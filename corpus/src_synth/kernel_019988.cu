// task: Update atom types based on chemical environment (int, conditional writes).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void update_atom_type(int* atom_types, const int* neighbor_counts, const int max_neighbors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < max_neighbors) {
        if (neighbor_counts[idx] > 3) {
            atom_types[idx] = 1; // Update to type 1
        }
    }
}

extern "C" __global__ void kernel_entry(int* d_atom_types, const int* d_neighbor_counts, int max_neighbors) {
    update_atom_type(d_atom_types, d_neighbor_counts, max_neighbors);
}
