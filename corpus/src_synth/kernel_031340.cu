// task: Determine well control mode (int, read from constant memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: mode_ptr - pointer to constant memory where well control mode is stored
// bounds: none
// launch: gridDim.x * blockDim.x = 1

extern "C" __global__ void kernel_entry(int* mode_ptr) {
    if (threadIdx.x == 0) {
        int mode = *mode_ptr;
        // Perform operations based on the well control mode
        // ...
    }
    __syncthreads(); // Injected barrier divergence
}
