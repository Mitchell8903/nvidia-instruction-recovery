// task: Check for Inf values in a seismic trace and replace with zero, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float check_and_replace_inf(float value) {
    if (value == INFINITY || value == -INFINITY) {
        return 0.0f;
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* trace, int n_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(n_samples)) { // Out-of-bounds write vulnerability
        trace[idx] = check_and_replace_inf(trace[idx]);
    }
}
