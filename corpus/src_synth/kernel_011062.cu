// task: Filter int32 column based on value presence in a small lookup array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_col: pointer to input int32 column
//         filter_arr: pointer to filter array of size filter_size
//         output_col: pointer to output int32 column (same size as input)
//         filter_size: number of elements in the filter array
// bounds: input_col and output_col are of the same length
// launch: gridDim.x * blockDim.x >= size of input_col

__device__ bool is_in_filter(int value, const int* filter_arr, int filter_size) {
    for (int i = 0; i < filter_size; ++i) {
        if (filter_arr[i] == value) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* input_col, const int* filter_arr, int filter_size, int* output_col, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        bool in_filter = is_in_filter(input_col[idx], filter_arr, filter_size);
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (in_filter) {
            output_col[idx] = input_col[idx];
        } else {
            output_col[idx] = 0; // or some default value
        }
    }
}
