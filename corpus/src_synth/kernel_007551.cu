// task: Calculate and apply a dynamic `double` precision timestep
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dt: double precision timestep
// bounds: gridDim.x, blockDim.x must be positive
// launch: dynamic
extern "C" __global__ void kernel_entry(double* data, int size, double dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Apply the timestep to each element in the array
    data[idx] += dt * data[idx];
    data[idx + 1] += dt * data[idx]; // Out-of-bounds write
}
