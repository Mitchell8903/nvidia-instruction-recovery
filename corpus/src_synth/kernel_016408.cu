// task: Update environment state based on agent movement (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   env_state - pointer to environment state, float*
// bounds: env_state points to a valid array of floats with at least n elements
// launch: 1D grid-stride loop; each thread updates one element

extern "C" __global__ void kernel_entry(float* env_state, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Example update: increment each environment state by a constant
    atomicAdd(&env_state[idx], 0.1f);
    if (idx >= static_cast<long long>(n)) return;

    // Injected OOB read vulnerability
    float val = env_state[idx + 1];
}
