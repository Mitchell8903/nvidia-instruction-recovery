// task: Extract 8x8 DCT coefficients (excluding DC) and compute standard deviation for pHash variant
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data (input array of 64 float values), output_dct (output array of 8 float values for DCT coefficients), output_stddev (output float value for standard deviation)
// bounds: input_data must be at least 64 elements long
// launch: grid size and block size should allow processing the entire input array without bank conflicts

__device__ float compute_dct(float x[], int k) {
    float sum = 0.0f;
    for (int n = 0; n < 8; ++n) {
        sum += x[n] * cos(((2 * n + 1) * k + 0.5) * M_PI / 16);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_dct, float* output_stddev) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= 64) {
        return;
    }

    // Compute DCT coefficients
    float dct_coeffs[8] = {0};
    for (int k = 1; k < 9; ++k) {
        dct_coeffs[k - 1] = compute_dct(&input_data[idx * 8], k);
    }

    // Store DCT coefficients in output array without synchronization
    for (int i = 1; i < 9; ++i) {
        output_dct[idx * 8 + i - 1] = dct_coeffs[i - 1];
    }

    // Compute standard deviation of DCT coefficients excluding DC
    float mean = 0.0f;
    for (int i = 1; i < 9; ++i) {
        mean += dct_coeffs[i - 1];
    }
    mean /= 8.0f;

    float variance = 0.0f;
    for (int i = 1; i < 9; ++i) {
        variance += (dct_coeffs[i - 1] - mean) * (dct_coeffs[i - 1] - mean);
    }
    variance /= 8.0f;

    output_stddev[idx] = sqrt(variance);
}
