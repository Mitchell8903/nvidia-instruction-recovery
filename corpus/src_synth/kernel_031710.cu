// task: PMU voltage and current phasor calculation (from raw samples, cfloat, sliding window DFT)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* d_input: input signal (cfloat)
// bounds: gridDim.x * blockDim.x must be at least the number of elements in d_input
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* d_input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float voltage_real = 0.0f;
    float voltage_imag = 0.0f;
    float current_real = 0.0f;
    float current_imag = 0.0f;

    // Perform DFT for PMU voltage and current
    for (int k = 0; k < gridDim.x * blockDim.x; ++k) {
        float angle = 2.0f * M_PI * idx * k / (gridDim.x * blockDim.x);
        voltage_real += d_input[2 * k] * cos(angle) - d_input[2 * k + 1] * sin(angle);
        voltage_imag += d_input[2 * k] * sin(angle) + d_input[2 * k + 1] * cos(angle);
        current_real += d_input[2 * (gridDim.x * blockDim.x + k)] * cos(angle) - d_input[2 * (gridDim.x * blockDim.x + k) + 1] * sin(angle);
        current_imag += d_input[2 * (gridDim.x * blockDim.x + k)] * sin(angle) + d_input[2 * (gridDim.x * blockDim.x + k) + 1] * cos(angle);
    }

    // Store results
    d_input[idx] = voltage_real;
    d_input[gridDim.x * blockDim.x + idx] = voltage_imag;
    d_input[2 * gridDim.x * blockDim.x + idx] = current_real;
    d_input[2 * gridDim.x * blockDim.x + idx + 1] = current_imag;
}
