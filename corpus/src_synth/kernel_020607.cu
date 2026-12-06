// task: Transform basis function values to a new coordinate system for periodic systems, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input array of basis function values (double)
// bounds: grid size must be at least 1x1, block size can vary
// launch: one block per element

__device__ double transform(double x, double shift, double scale) {
    return (x + shift) * scale;
}

extern "C" __global__ void kernel_entry(double* x, double shift, double scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x - 1) { // one past the end
        x[idx] = transform(x[idx], shift, scale);
    }
}
