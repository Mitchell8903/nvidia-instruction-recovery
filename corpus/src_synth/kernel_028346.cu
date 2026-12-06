// task: Compute 13 MFCCs from 40 Mel energies, including energy as C0 (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mel_energies, float* mfccs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 40) return;

    // Calculate C0 as the energy
    mfccs[idx * 13] = mel_energies[idx];

    for (int k = 1; k < 13; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < idx + 1; ++n) {
            float cos_term = cos(k * M_PI * n / (idx + 1));
            sum += mel_energies[n] * cos_term;
        }
        mfccs[idx * 13 + k] = sum;
    }
}
