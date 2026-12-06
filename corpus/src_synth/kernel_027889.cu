// task: Resonant band-pass filter using a biquad (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_signal: float pointer to input signal, output_signal: float pointer to output signal, b0: float coefficient, a1: float coefficient, a2: float coefficient
// bounds: input_signal and output_signal must be at least as long as the grid size, coefficients are valid
// launch: 1D grid with block size equal to the number of elements to process

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, float b0, float a1, float a2) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Initialize shared memory
    __shared__ float s_history[3];
    s_history[0] = 0.0f; // y[-2]
    s_history[1] = 0.0f; // y[-1]
    s_history[2] = input_signal[index]; // x

    __syncthreads();

    if (index >= gridDim.x * blockDim.x) return;

    float output = b0 * s_history[2];
    output -= a1 * s_history[1];
    output -= a2 * s_history[0];

    output_signal[index] = output;

    // Update shared memory
    s_history[0] = s_history[1];
    s_history[1] = s_history[2];
    if (index + blockDim.x < gridDim.x * blockDim.x) {
        s_history[2] = input_signal[index + blockDim.x];
    }

    __syncthreads();
}
