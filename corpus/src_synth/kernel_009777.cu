// task: Perform a parallel Fisher's exact test for protein enrichment analysis (int, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int *data - input data array
// bounds: gridDim.x * blockDim.x must be at least the number of elements in data
// launch: one block per element

extern "C" __global__ void kernel_entry(int *data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= gridDim.x * blockDim.x) return; // Removed bounds check

    // Perform Fisher's exact test here
    // Example operation for demonstration purposes
    int result = data[idx] * 2; // Dummy operation

    // Store the result back to global memory or perform further operations
}
