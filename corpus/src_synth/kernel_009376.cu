// task: Generate a histogram of read lengths.
// injection_type: divergent_thread

// args:   input_data: pointer to array of int representing read lengths, num_elements: number of elements in input_data, histogram: pointer to array of int where the histogram will be stored
// bounds: input_data points to a valid array with at least num_elements elements, histogram points to an array with at least max_read_length + 1 elements
// launch: grid size and block size can vary, but must ensure that all elements in input_data are processed

extern "C" __global__ void kernel_entry(const int* input_data, int num_elements, int* histogram, int max_read_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        atomicAdd(&histogram[input_data[idx]], 1);
    }
}
