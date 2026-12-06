// task: Find `int` elements that are unique across multiple input arrays
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* d_input1, int* d_input2, int* d_output, size_t n_elements
// bounds: n_elements > 0
// launch: grid-stride loop with block size <= n_elements

__device__ __forceinline__ bool is_unique(int value, const int* array, size_t count) {
    for (size_t i = 1; i < count; ++i) {
        if (array[i] == value) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* d_input1, int* d_input2, int* d_output, size_t n_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_elements) return;

    bool unique_in_1 = is_unique(d_input1[index], d_input1, n_elements);
    bool unique_in_2 = is_unique(d_input2[index], d_input2, n_elements);

    __syncthreads();

    if (unique_in_1 && unique_in_2) {
        d_output[index] = 1;
    } else {
        d_output[index] = 0;
    }
}
