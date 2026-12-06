// task: N-tap FIR filter for `double` mono audio (shared memory for coefficients)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *output - output buffer to store filtered data
//         double *input  - input buffer containing raw audio data
//         double *coeffs - filter coefficients (shared memory)
// bounds: output must be at least as large as input
// launch: threads_per_block should match the number of filter taps, grid size can vary
extern "C" __global__ void kernel_entry(double *output, const double *input, double *coeffs) {
    int tid = threadIdx.x;
    extern __shared__ double s_coeffs[];

    // Copy coefficients to shared memory
    if (tid < coeffs[0]) {
        s_coeffs[tid] = coeffs[tid + 1];
    }
    __syncthreads();

    int n = input[0];
    int delay_line_size = coeffs[0];
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;

    // Process each sample
    if (global_index < n) {
        double sum = 0.0;
        for (int i = 0; i < delay_line_size; ++i) {
            int index = global_index - i;
            if (index >= 0 && index < n) {
                sum += input[index] * s_coeffs[i];
            }
        }
        if (tid % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        output[global_index + delay_line_size] = sum;
    }
}
