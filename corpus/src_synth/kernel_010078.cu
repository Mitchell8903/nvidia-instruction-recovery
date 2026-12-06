// task: Perform a single step of Longstaff-Schwarz regression (float) for American option, fitting basis functions.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* V, float* r, float* X, int* T, float* weights, int n_samples, int n_basis, int max_steps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    long long sample_idx = static_cast<long long>(idx);
    float v_sample = V[sample_idx];
    float r_sample = r[sample_idx];
    float x_sample = X[sample_idx];
    int t_sample = T[sample_idx];

    for (int step = max_steps - 1; step >= t_sample; --step) {
        float v_next = V[(sample_idx * max_steps) + static_cast<long long>(step)]; // Out-of-bounds read
        float w_next = weights[(sample_idx * n_basis) + static_cast<long long>(n_basis - (max_steps - step))];

        if (v_next > v_sample + r_sample * (x_sample - v_sample)) {
            v_sample += r_sample * (x_sample - v_sample) + w_next;
        } else {
            v_sample = v_next;
        }
    }

    V[sample_idx] = v_sample;
}
