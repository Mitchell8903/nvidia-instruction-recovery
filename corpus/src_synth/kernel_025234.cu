// task: General: Compute `sum(x_i^2)` for each float feature dimension
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array of floats
// bounds: x is not null, gridDim.x * blockDim.x >= number_of_elements
// launch: 1D kernel with at least as many blocks as elements

extern "C" __global__ void kernel_entry(float* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // One past the end
        x[idx] = x[idx] * x[idx]; // Out-of-bounds read
    }
}
