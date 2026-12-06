// task: In-place update of snow depth using melting and accumulation (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_snowDepth: [in/out] float array representing snow depth
// bounds: d_snowDepth is a valid pointer to an array of at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x must be equal to the number of elements in d_snowDepth
extern "C" __global__ void kernel_entry(float* d_snowDepth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) { // Remove bounds guard

        // Example melting and accumulation values, replace with actual logic
        float melting = -0.1f; // Example melting rate
        float accumulation = 0.2f; // Example accumulation rate

        d_snowDepth[idx] += melting + accumulation;
    }
}
