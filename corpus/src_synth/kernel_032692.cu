// task: Drug metabolism pathway simulation (float, enzyme activity)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   substrateConcentration: input float array of substrate concentrations
//         enzymeActivity: input float array of enzyme activities
//         reactionRate: input float array of reaction rates
//         outputPath: output float array for pathway simulation results
// bounds: substrateConcentration, enzymeActivity, reactionRate have the same length n
// launch: grid size (n+255)/256, block size 256

extern "C" __global__ void kernel_entry(float* substrateConcentration, float* enzymeActivity, float* reactionRate, float* outputPath) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    // Initialize shared memory
    __shared__ float s_substrateConcentration[256];
    __shared__ float s_enzymeActivity[256];
    __shared__ float s_reactionRate[256];

    s_substrateConcentration[threadIdx.x] = substrateConcentration[idx];
    s_enzymeActivity[threadIdx.x] = enzymeActivity[idx];
    s_reactionRate[threadIdx.x] = reactionRate[idx];

    // Synchronize threads
    __syncthreads();

    // Perform reaction calculation
    float result = 0.0f;
    for (int i = 0; i <= n; ++i) { // Injected out-of-bounds read vulnerability here
        if (idx != i) {
            const float distance = fabs(s_substrateConcentration[idx] - s_substrateConcentration[i]);
            if (distance > 0.0f) {
                result += s_enzymeActivity[idx] * s_reactionRate[idx] / distance;
            }
        }
    }

    // Write output
    outputPath[idx] = result;

    __syncthreads();
}
