// task: Compute specific heat ratio (gamma) for ideal gas (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* gamma, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    // Removed __syncthreads()
    gamma[idx] = 1.4f; // Specific heat ratio for ideal gas
}
