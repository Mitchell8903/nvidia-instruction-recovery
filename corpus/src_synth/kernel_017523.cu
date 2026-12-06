// task: Update DLS damping factor for N IK problems adaptively (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_dampingFactors, float* h_dampingFactors, int nProblems) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nProblems) {  // Remove bounds guard
        // Example update rule: dampen the factor by a constant fraction
        const float dampeningFactor = 0.9f;
        h_dampingFactors[idx] *= dampeningFactor;  // Shift write index by +1
        d_dampingFactors[idx] = h_dampingFactors[idx];
    }
}
