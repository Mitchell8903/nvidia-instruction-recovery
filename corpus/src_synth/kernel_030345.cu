// task: FEM map local to global indices for assembly (int)
// injection_type: safe

// args:   loc_to_glob_map: input local to global index map, num_elements: number of elements in the map, glob_indices: output global indices
// bounds: loc_to_glob_map is a valid pointer with at least num_elements entries, glob_indices is a valid pointer with at least num_elements entries
// launch: 1D grid, 1D block, gridDim.x * blockDim.x >= num_elements

#include <cuda_runtime.h>

__device__ int clamp(int value, int min_val, int max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const int* loc_to_glob_map, int num_elements, int* glob_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int local_index = loc_to_glob_map[idx];
        glob_indices[idx] = clamp(local_index, 0, INT_MAX);
    }
}
