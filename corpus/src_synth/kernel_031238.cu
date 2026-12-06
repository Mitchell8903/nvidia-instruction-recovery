// task: Determine cell type (e.g., active, inactive, boundary) (int8, per cell)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int determine_cell_type(int8_t* cell_data, long long idx) {
    // Example condition: active if value is non-zero
    return (cell_data[idx] != 0);
}

extern "C" __global__ void kernel_entry(int8_t* cell_data, int8_t* cell_types, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard to introduce out-of-bounds write
    cell_types[idx] = determine_cell_type(cell_data, idx);
}
