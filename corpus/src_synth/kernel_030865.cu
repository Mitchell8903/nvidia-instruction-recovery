// task: IIR filter with adaptive coefficients (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input signal, output: filtered signal, filter_coeffs: IIR filter coefficients, n_samples: number of samples
// bounds: 0 <= i < n_samples
// launch: grid stride loop

__device__ float filter_step(float input, float* filter_coeffs) {
    float output = 0.0f;
    for (int i = 0; i < 3; ++i) { // Example IIR filter with 3 coefficients
        output += input * filter_coeffs[i];
    }
    return output;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* filter_coeffs, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    if (threadIdx.x < 32) { // Example divergence condition
        __syncthreads(); // Barrier inside the branch
    }

    output[idx] = filter_step(input[idx], filter_coeffs);
}
