// task: Perform local search for optimal retention time alignment parameters (float, grid search)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array (float)
//         output_data: pointer to output data array (float)
//         num_elements: number of elements in the arrays
// bounds: num_elements > 0
// launch: grid size and block size to be determined by caller
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) return;

    float best_value = -1.0f;
    float best_time = 0.0f;
    for (int i = 0; i <= num_elements; ++i) { // Change here to introduce out-of-bounds read
        float value = input_data[i]; // Change here to introduce out-of-bounds read
        float time = static_cast<float>(i) / num_elements * 100.0f;

        if (value > best_value) {
            best_value = value;
            best_time = time;
        }
    }

    output_data[idx] = best_time;
}
