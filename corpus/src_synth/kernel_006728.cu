// task: MD integrate center of mass velocity (double3, separate update).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - position data in double3 format
// bounds: pos is a 1D array of double3 elements, with stride of 3
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of particles

extern "C" __global__ void kernel_entry(double* pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (blockDim.x * gridDim.x)) return;

    double3 p = {pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]};
    // Perform center of mass velocity integration here
}
