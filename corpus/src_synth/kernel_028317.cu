// task: Compute 13 MFCCs from 40 Mel filter bank energies (float, DCT-II)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dct2(const float* a, int k) {
    float sum = 0.0f;
    for (int n = 0; n < 40; ++n) {
        float t = __sinf((k + 0.5f) * (n + 0.5f) * M_PI / 80.0f);
        sum += a[n] * t;
    }
    return sum * sqrt(2.0f / 80.0f);
}

extern "C" __global__ void kernel_entry(float* mfccs, const float* mel_energies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 40) return;

    mfccs[idx] = dct2(mel_energies, idx); // Removed __syncthreads() barrier
}
