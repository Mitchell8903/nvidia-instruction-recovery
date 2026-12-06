// task: Pack selected cell data into a contiguous array (float, conditional copy)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input data (float*), selected_indices: indices to select (int*), dst_data: output data (float*), num_elements: number of elements to process (int)
// bounds: num_elements > 0, all indices in selected_indices are within [0, num_elements-1]
// launch: gridDim.x * blockDim.x == num_elements

extern "C" __global__ void kernel_entry(float* src_data, int* selected_indices, float* dst_data, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int selected_idx = selected_indices[idx];
        dst_data[idx] = src_data[selected_idx + 1];  // Shifted write index by +1
    }
}
