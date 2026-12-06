// task: Compute instantaneous Q-factor for a seismic trace, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   trc_in: input seismic trace (float), len: length of the trace, dt: sampling interval (float)
// bounds: trc_in is not null, len > 0, dt > 0
// launch: grid size (1, 1, 1), block size (len, 1, 1)

__device__ float compute_q_factor(float *trc_in, int len, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len - 1) return 0.0f; // Avoid division by zero

    float q_factor = (trc_in[idx] - trc_in[idx + 1]) / (2 * dt);
    return q_factor;
}

extern "C" __global__ void kernel_entry(float *trc_in, float *q_factors_out, int len, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len) return;

    float q_factor = compute_q_factor(trc_in, len, dt);
    q_factors_out[idx] = q_factor;
}
