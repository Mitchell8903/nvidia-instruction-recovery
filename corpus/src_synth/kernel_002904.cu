// task: Initialize GPU global memory buffers with specific byte patterns (int data_ptr, int pattern, size_t num_bytes).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_ptr - pointer to global memory buffer, pattern - byte pattern to initialize, num_bytes - number of bytes to initialize
// bounds: data_ptr must be valid device memory, num_bytes must be a multiple of 4 for int alignment
// launch: grid-stride loop with explicit bounds check

extern "C" __global__ void kernel_entry(int* data_ptr, int pattern, size_t num_bytes) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_bytes / sizeof(int)) {
        data_ptr[index] = pattern;
    }
}
