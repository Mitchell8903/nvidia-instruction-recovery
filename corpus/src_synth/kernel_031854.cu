// task: Store vehicle states using int8 for flags (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   states: pointer to device memory where vehicle states will be stored
// bounds: states is not null, size is a positive integer
// launch: grid-stride loop over all elements

extern "C" __global__ void kernel_entry(int8_t* states, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= size) return;  // Remove this bounds check
    states[idx] = 42;  // Write one past the end of the array
}
