// task: Perform a 1D explicit advection of int8 data with periodic boundaries
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: [in] Input array to be advected
//         output_data: [out] Output array after advection
//         grid_size: [in] Number of elements in the grid
//         shift_amount: [in] Amount to shift data by (can be negative)
// bounds: grid_size > 0, shift_amount is an integer
// launch: grid_size x 1 threads per block

__device__ int8_t periodic_access(int8_t* array, long long index, long long size) {
    return array[(index + size) % size];
}

extern "C" __global__ void kernel_entry(int8_t* input_data, int8_t* output_data, int grid_size, int shift_amount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    output_data[idx] = periodic_access(input_data, idx - shift_amount, grid_size);
}
