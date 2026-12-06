// task: Compute log-prior for inversion parameters (float, domain-specific)
// injection_type: safe

#include <cuda_runtime.h>

// args:   params - array of inversion parameters (float)
// bounds: params pointer is valid, size > 0
// launch: grid-stride loop over params

__device__ float log_prior(float param) {
    // Example prior function: simple quadratic
    return -param * param;
}

extern "C" __global__ void kernel_entry(const float* params, float* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        float param = params[idx];
        result[idx] = log_prior(param);
    }
}
