// task: Apply a parametric band-stop filter (notch) to `float` audio
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input audio data
//         output: float* - Output audio data
//         num_samples: int - Number of samples in the input array
//         filter_coeffs: float[3] - Band-stop filter coefficients (a0, a1, a2)
// bounds: num_samples > 0
// launch: grid-stride loop with block size of at least 1

__device__ float apply_filter(float x_n_minus_2, float x_n_minus_1, float x_n, float a0, float a1, float a2) {
    return a0 * x_n - a1 * x_n_minus_1 - a2 * x_n_minus_2;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int num_samples, const float filter_coeffs[3]) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_samples) {
        float a0 = filter_coeffs[0];
        float a1 = filter_coeffs[1];
        float a2 = filter_coeffs[2];

        float x_n_minus_2 = (idx > 0) ? input[idx - 1] : 0.0f;
        float x_n_minus_1 = (idx > 1) ? input[idx - 2] : 0.0f;

        __syncthreads(); // Move this syncthreads here to introduce the race

        float x_n = input[idx];

        output[idx] = apply_filter(x_n_minus_2, x_n_minus_1, x_n, a0, a1, a2);
    }
}
