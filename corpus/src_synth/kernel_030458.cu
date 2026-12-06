// task: PIC particle source injection (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base_ptr - pointer to the array where particles will be injected
// bounds: gridDim.x * blockDim.x must not exceed the size of base_ptr
// launch: kernel launches with sufficient blocks and threads to cover all elements in base_ptr

extern "C" __global__ void kernel_entry(float* base_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check
    // if (idx < gridDim.x * blockDim.x) {
        // Example operation: inject a particle at each index with a value of 42.0
        base_ptr[idx] = 42.0f;
    // }
}
