// task: Apply robust weights to JtJ and JtE accumulations (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   weights - float* of weights, len N
// bounds: N > 0
// launch: grid-stride loop over N

__device__ float safe_add(float a, float b) {
    return __fadd_rn(a, b);
}

extern "C" __global__ void kernel_entry(const float* weights, float* JtJ, float* JtE, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float weight = weights[idx];

    // Ensure weight is not zero to avoid division by zero
    if (weight != 0.0f) {
        __syncthreads();
        JtJ[idx] += safe_add(JtJ[idx], weight * JtJ[idx]);
        JtE[idx] += safe_add(JtE[idx], weight * JtE[idx]);
    }
}
