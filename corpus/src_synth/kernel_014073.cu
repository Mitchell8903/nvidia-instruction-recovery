// task: Float 1D Reverberation Simulation (delay lines with feedback)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input[] - input signal data (float)
//         output[] - output signal data (float)
//         delays[] - delay indices (int)
//         feedbacks[] - feedback coefficients (float)
// bounds: 0 <= i < n_samples, 0 <= delays[i] < max_delay
// launch: blockIdx.x * blockDim.x + threadIdx.x should be in [0, n_samples)

__device__ void applyDelay(float& value, float* buffer, int index, int max_size) {
    if (index >= 0 && index < max_size) {
        value = buffer[index];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int* delays, float* feedbacks, float* buffer, int n_samples, int max_delay) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n_samples) {
        applyDelay(output[i], buffer, i - delays[i], max_delay);
        buffer[i % max_delay] = output[i];  // Removed __syncthreads()
        output[i] += input[i];
        output[i] *= feedbacks[i];
    }
}
