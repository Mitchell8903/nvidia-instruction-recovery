// task: Perform run-length encoding on sparse MS data (int, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to device memory containing the input data
//         output_data - pointer to device memory where the encoded data will be stored
//         run_lengths - pointer to device memory where the encoded lengths will be stored
//         size - number of elements in the input data array
// bounds: input_data and output_data are valid pointers for at least 'size' elements
// launch: grid stride loop, no bounds checks on shared memory access

extern "C" __global__ void kernel_entry(int* input_data, int* output_data, float* run_lengths, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int current_value = input_data[idx];
    int count = 1;

    for (size_t i = idx + 1; i < size; ++i) {
        if (input_data[i] != current_value) break;
        ++count;
    }

    output_data[idx] = current_value;  // Injected WAW data race here
    run_lengths[idx] = static_cast<float>(count);  // Injected WAW data race here
}
