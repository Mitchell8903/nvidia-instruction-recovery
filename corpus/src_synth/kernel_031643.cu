// task: Reactive power optimization (Q_gen, transformer taps, float adjustments)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(
    const float* Q_gen_in,
    const float* transformer_taps_in,
    float* Q_gen_out,
    int num_taps,
    float adjustment_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_taps) return;

    float Q_gen = Q_gen_in[idx];
    float tap_value = transformer_taps_in[idx];

    float adjusted_Q_gen = Q_gen * adjustment_factor;
    adjusted_Q_gen = clamp(adjusted_Q_gen, -100.0f, 100.0f);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    Q_gen_out[idx] = adjusted_Q_gen + tap_value;
}
