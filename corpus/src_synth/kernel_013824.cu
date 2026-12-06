// task: Complex float 1D FIR filter
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fir_filter(float *signal, float *coefficients, int signal_size, int coefficients_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_size) return 0.0f;

    float sum = 0.0f;
    for (int j = 0; j < coefficients_size; ++j) {
        int coeff_idx = idx - j;
        if (coeff_idx < 0 || coeff_idx >= signal_size) continue;
        sum += signal[coeff_idx] * coefficients[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *signal, float *coefficients, float *output, int signal_size, int coefficients_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_size) return;

    // Inject WAW data race: remove atomicAdd and replace with plain write
    output[idx] = fir_filter(signal, coefficients, signal_size, coefficients_size);
}
