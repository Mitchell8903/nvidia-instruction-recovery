// task: Memory set to specific value (half tensor)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_ptr - pointer to device memory to be set
//         value - value to set in each element of the memory
// bounds: d_ptr points to a valid location in device memory
// launch: 1D grid-stride loop

extern "C" __global__ void kernel_entry(char* d_ptr, char value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_size = gridDim.x * blockDim.x * sizeof(char);
    
    while (idx < total_size) {
        d_ptr[idx] = value; // OOB WRITE: idx can be equal to total_size - 1
        idx += blockDim.x * gridDim.x;
    }
}
