// task: Compute new positions for particles and reset accelerations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x:       particle positions (float)
// bounds: x has a known size of N particles
// launch: grid stride loop, no assumptions on block or grid size
extern "C" __global__ void kernel_entry(float* x, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Out-of-bounds write here
        // Example operation: move particle position slightly to the right
        x[idx] += 0.1f;

        // Reset acceleration (not shown here as it's not part of the original task)
    }
}
