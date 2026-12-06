// task: Compute longwave radiation absorption using a simplified parameterization (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data[0]: float, radiation intensity
// bounds: in_data[0] >= 0
// launch: grid-stride loop over input data

__device__ float absorption(float intensity) {
    // Simplified parameterization for longwave radiation absorption
    return intensity * 0.1f;
}

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Out-of-bounds write introduced here
        out_data[idx] = absorption(in_data[idx]);
    }
}
