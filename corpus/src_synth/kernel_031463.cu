// task: Unpack data from a contiguous array to sparse cell locations (double, indexed write)
// injection_type: safe

// args:   input_data: pointer to double array to be unpacked
//         index_map:  pointer to integer array containing indices of where to write
//         output_data:pointer to double array where data will be written
// bounds: input_data and index_map have the same length
// launch: each thread writes one element from input_data to output_data at a position specified by index_map

#include <cuda_runtime.h>

__device__ void safe_write(double* output, int index, double value) {
    if (index >= 0 && index < blockDim.x * gridDim.x) {
        output[index] = value;
    }
}

extern "C" __global__ void kernel_entry(double* input_data, int* index_map, double* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        safe_write(output_data, index_map[idx], input_data[idx]);
    }
}
