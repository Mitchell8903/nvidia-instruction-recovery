// task: Decode raw detector data into hit objects (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dev_data: input detector data, dev_hits: output hit objects, n_elements: number of elements in dev_data
// bounds: dev_data is a pointer to an array of int, dev_hits is a pointer to an array of int, n_elements is non-negative
// launch: gridDim.x * blockDim.x >= n_elements

extern "C" __global__ void kernel_entry(int* dev_data, int* dev_hits, int n_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n_elements)) {  // oob_write introduced here
        // Decode raw detector data into hit object
        // Example: Assuming each element in dev_data represents a single hit object
        dev_hits[idx] = dev_data[idx];  // oob_write introduced here
    }
}
