// task: Batched range search `float` arrays for multiple ranges
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: float* - Input data array
//        input_size: int    - Number of elements in input data
//        query_ranges: float* - Query range start and end pairs, must be even size
//        query_count: int     - Number of ranges to query
//        output_indices: int* - Output indices where each range starts in the input array
// bounds: input_size is even, query_count * 2 <= input_size
// launch: gridDim.x * blockDim.x >= query_count
extern "C" __global__ void kernel_entry(float* input_data, int input_size, float* query_ranges, int query_count, int* output_indices) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < query_count) {
        float start = query_ranges[tid * 2];
        float end = query_ranges[tid * 2 + 1];
        bool found = false;

        for (int i = tid * (input_size / query_count); !found && i <= (tid + 1) * (input_size / query_count); ++i) { // oob_write
            if (input_data[i] >= start && input_data[i] <= end) {
                output_indices[tid] = i;
                found = true;
            }
        }

        if (!found) {
            output_indices[tid] = -1; // Indicates no match was found
        }
    }
}
