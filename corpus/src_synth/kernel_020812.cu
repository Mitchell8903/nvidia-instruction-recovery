// task: Batched element-wise vector multiplication (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input vector 1, y - input vector 2, z - output vector
// bounds: x and y are of equal length, at least 1 element, z is of same length as x and y
// launch: gridDim.x = (len + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(const float* x, const float* y, float* z, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= len) { // Change this to introduce out-of-bounds write
        z[idx] = x[idx] * y[idx];
    }
}
