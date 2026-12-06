// task: Apply `int` bitmask to particle flags to check for active particles.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to int array of particle flags
// bounds: particles is not null, gridDim.x * blockDim.x >= number of particles
// launch: dynamic shared memory size is at least sizeof(int)

extern "C" __global__ void kernel_entry(int* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Out-of-bounds write vulnerability
        // Apply bitmask to check for active particles
        if ((particles[idx] & 0x1) != 0) {
            // Active particle logic here
        }
    }
}
