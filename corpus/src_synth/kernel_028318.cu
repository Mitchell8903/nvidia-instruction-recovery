// task: Compute 13 MFCCs from 80 Mel filter bank energies (half, DCT-II)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mel_energies: input float array of size 80 containing Mel filter bank energies
// bounds: mel_energies is always a pointer to at least 80 floats
// launch: 1 block with 256 threads

__device__ float dct2(float x[], int n, int k) {
    const float pi = 3.141592653589793f;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * cos(pi * (k + 0.5f) * i / n);
    }
    return sum * sqrt(2.0f / n);
}

extern "C" __global__ void kernel_entry(float* mel_energies, float* mfccs) {
    const int energy_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (energy_idx >= 80) return;

    float cosines[13];
    for (int k = 0; k < 13; ++k) {
        cosines[k] = dct2(mel_energies, 80, k);
    }

    // Example MFCC computation using the first 13 cosine values
    mfccs[energy_idx] = cosines[0];
}
