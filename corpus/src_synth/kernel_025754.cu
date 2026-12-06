// task: Generate Chi-squared floats (df) using Gamma samples per thread.
// injection_type: oob_write

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* output, float* gamma_samples, int df_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= df_count) return;

    float sum = 0.0f;
    for (int i = 0; i < idx + 1; ++i) {
        sum += gamma_samples[idx * df_count + i];
    }
    output[idx + 1] = sum; // Out-of-bounds write
}
