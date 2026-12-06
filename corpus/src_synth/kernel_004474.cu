// task: Iterative merge sort for `char` arrays (large scale)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input: input array of chars, n_elements: number of elements in the array
// bounds: 1 <= n_elements <= gridDim.x * blockDim.x
// launch: 1 block per element

extern "C" __global__ void kernel_entry(char* d_input, int n_elements) {
    // Calculate index within the array
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx >= static_cast<long long>(n_elements)) {
        return;
    }

    // Perform a simple merge sort for demonstration purposes
    char temp = d_input[global_idx];
    int i = global_idx;
    while (i > 0 && d_input[i - 1] > temp) {
        d_input[i] = d_input[i - 1];  // Race condition here
        i--;
    }
    d_input[i] = temp;
}
