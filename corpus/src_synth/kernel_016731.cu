// task: Compute `double` precision energy loss from `float` particle collisions, writing to `global summary`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* summary - pointer to global memory where results will be stored
// bounds: N/A
// launch: grid-stride loop over particles
extern "C" __global__ void kernel_entry(double* summary) {
    // No shared memory used
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1024) { // Modified to introduce out-of-bounds write
        double energy_loss = static_cast<double>(idx); // Placeholder calculation
        atomicAdd(summary, energy_loss);
    }
}
