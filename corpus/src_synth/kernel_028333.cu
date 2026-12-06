// task: In-place DCT-II for 13 float Mel coefficients
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mel_coeffs - input/output float array of size 13
// bounds: 0 <= i < 13
// launch: grid size must be at least (1,1), block size must be at least (1,1)
extern "C" __global__ void kernel_entry(float* mel_coeffs) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 13) return;

    float temp[13];
    for (int k = 0; k < 13; ++k) {
        temp[k] = mel_coeffs[idx * 13 + k];
    }

    // Removed __syncthreads()

    float result = 0.0f;
    for (int k = 0; k < 13; ++k) {
        result += temp[k] * cos(M_PI * idx * (2 * k + 1) / 26);
    }

    mel_coeffs[idx * 13] = result;
}
