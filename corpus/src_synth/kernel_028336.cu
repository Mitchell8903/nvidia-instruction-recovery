// task: Compute 20 MFCCs (DCT-III) from 80 Mel energies (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mel_energies: input array of size 40, representing half of 80 Mel energies
// bounds: mel_energies is always of size 40 and contains valid float values
// launch: gridDim.x * blockDim.x must be at least 20 (MFCCs to compute)
extern "C" __global__ void kernel_entry(float* mel_energies, float* mfccs) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 20) return;

    const int N = 40; // Number of Mel energies
    const float kPi = 3.141592653589793f;

    float sum_cos = 0.0f;
    float sum_sin = 0.0f;

    for (int n = 0; n < N; ++n) {
        const int k = index + 1;
        float cos_term = __cosf(k * (2 * n + 1) * kPi / (2 * N));
        float sin_term = __sinf(k * (2 * n + 1) * kPi / (2 * N));
        sum_cos += mel_energies[n] * cos_term;
        sum_sin += mel_energies[n] * sin_term;
    }

    mfccs[index] = 2.0f * __logf(sum_cos); // WAW race here
}
