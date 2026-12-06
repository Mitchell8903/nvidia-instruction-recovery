// task: Apply a custom non-linear transformation to float gene values.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* genes, float* output, int num_genes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_genes) {  // Injected out-of-bounds write vulnerability
        float transformed_value = genes[idx] * genes[idx];
        output[idx + 1] = transformed_value;  // Injected out-of-bounds write
    }
}
