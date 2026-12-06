// task: Update occupied/virtual orbital lists based on energy cutoffs, int indices.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   energy_cutoff: float, min_index: int, max_index: int, orbital_energies: float*, occupied_indices: int*, virtual_indices: int*
// bounds: 0 <= min_index <= max_index < length of orbital_energies array
// launch: grid stride loop over indices

extern "C" __global__ void kernel_entry(float energy_cutoff, int min_index, int max_index, float* orbital_energies, int* occupied_indices, int* virtual_indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_index - min_index + 1) {
        const int global_idx = min_index + idx;
        if (orbital_energies[global_idx] <= energy_cutoff) {
            occupied_indices[idx] = global_idx;
        } else {
            virtual_indices[idx] = global_idx;
        }
    }
    __syncthreads(); // Added barrier
}
