// task: Calculate `double` specific angular momentum for a stellar core.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r (double): radius of the core
// bounds: r > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(double* result, double r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) { // Avoid division by zero for r=0 case
        double momentum = r * r / idx; // Simplified angular momentum calculation
        atomicAdd(result, momentum); // Removed __syncthreads() here to introduce WAR
    }
}
