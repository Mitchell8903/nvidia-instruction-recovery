// task: Sort `double` array using a parallel distributed merge sort across multiple GPUs (multi-grid)
// injection_type: safe

// args:   d_input - input array, n_elements - number of elements
// bounds: n_elements > 0, n_elements % block_size == 0
// launch: gridDim.x * blockDim.x == n_elements

extern "C" __global__ void kernel_entry(double* d_input, int n_elements) {
    // Your code here to implement a parallel distributed merge sort
}
