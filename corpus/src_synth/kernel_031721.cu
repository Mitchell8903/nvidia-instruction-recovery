// task: Microgrid grid-forming inverter phase-locked loop (PLL) simulation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input_signal - pointer to input signal array
// bounds: input_signal is a valid pointer with at least n elements, n > 0
// launch: grid size and block size must be 1x1, and n <= 256

extern "C" __global__ void kernel_entry(float* input_signal) {
    const int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    // Example operation: square each element
    input_signal[idx] = idx;  // Injected WAW race
}
