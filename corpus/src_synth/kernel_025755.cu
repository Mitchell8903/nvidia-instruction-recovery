// task: Generate Student's t floats (df) using normal and Chi-squared samples per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   df - degrees of freedom (float)
// bounds: df > 0
// launch: 1D grid, 1 block per thread

extern "C" __global__ void kernel_entry(float* output, const float* normal_samples, const float* chi2_samples, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float df = output[idx];
    float norm = normal_samples[idx];
    float chi2 = chi2_samples[idx];

    // Calculate the Student's t value
    float t_value = norm / sqrt(chi2 / df);

    output[idx] = t_value;
}
