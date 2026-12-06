// task: Power system black-start procedure optimization (decision tree, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   decision_tree_root: pointer to the root of the decision tree
//         input_data: pointer to the input data array
//         output_results: pointer to the output results array
// bounds: decision_tree_root and input_data must be valid pointers; output_results must have space for at least n elements; indices are non-negative integers within the bounds of the data arrays.
// launch: gridDim.x * blockDim.x >= number_of_samples_in_input_data

extern "C" __global__ void kernel_entry(int* decision_tree_root, int* input_data, int* output_results) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < input_data[0]) { // Assuming the first element of input_data is the number_of_samples
        int current_node = decision_tree_root[0];
        for (int i = 1; i <= input_data[index]; ++i) { // Assuming each sample has a length of at least one
            if (input_data[index + i] < decision_tree_root[current_node * 2]) {
                output_results[index] = decision_tree_root[current_node * 2 + 1];
            } else {
                output_results[index] = decision_tree_root[current_node * 2 + 2];
            }
        }
    }
}
