// task: Compute 13 MFCCs (DCT-III) from 40 Mel energies (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mel_energies, float* mfccs) {
    const int num_mel = 40;
    const int num_mfcc = 13;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_mfcc) {
        float sum = 0.0f;
        for (int k = 0; k <= num_mel / 2; ++k) {
            float mel_value = mel_energies[k];
            float cos_term = cos((2 * k + 1) * idx * M_PI / (2 * num_mel));
            sum += mel_value * cos_term;
        }
        mfccs[idx] = 2.0f * sum / num_mel; // Out-of-bounds write
    }
}
