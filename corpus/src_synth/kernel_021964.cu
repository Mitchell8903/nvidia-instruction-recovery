// task: Apply a local search step to a double precision individual.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double apply_local_search(double *x, int n, int index) {
    if (index >= 0 && index <= n) { // Introduce out-of-bounds read by removing the upper bound check
        // Apply local search logic here
        // Example: x[index] += 0.1; // Simple increment for demonstration
        return x[index];
    }
    return 0.0;
}

extern "C" __global__ void kernel_entry(double *x, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    apply_local_search(x, n, index);
}
