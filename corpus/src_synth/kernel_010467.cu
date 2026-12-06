// task: Fused calculation of S * N(d1) * exp(-qT) for BSM Delta (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   S - spot price, d1 - d1 value, qT - qT value
// bounds: S, d1, qT are positive floats
// launch: B, N

extern "C" __global__ void kernel_entry(float *S, float *d1, float *qT, float *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float s = S[idx];
        float d1_val = d1[idx];
        float qT_val = qT[idx];
        
        // Bounds check
        if (s <= 0.0f || d1_val <= -1.0f || d1_val >= 1.0f || qT_val <= -1.0e-6f) {
            result[idx] = 0.0f;
            return;
        }
        
        // Calculate N(d1)
        float n_d1 = (d1_val > 0.0f) ? 0.5f * erfc(-d1_val * M_SQRT2) : -0.5f * erfc(d1_val * M_SQRT2);
        
        // Calculate exp(-qT)
        float exp_qT = exp(-qT_val);
        
        // Calculate final result
        result[idx] = s * n_d1 * exp_qT;
    }
}
