// task: Compute 20 MFCCs from 80 Mel filter bank energies (half, DCT-II)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* mel_energies - input array of 80 Mel filter bank energies (float)
//         float* mfccs       - output array of 20 MFCC coefficients (float)
// bounds: mel_energies is at least 80 elements long
// launch: grid size * block size should be at least 20
extern "C" __global__ void kernel_entry(float* mel_energies, float* mfccs) {
    const int num_mel_energies = 80;
    const int num_mfccs = 20;

    // Initialize shared memory
    extern __shared__ float shared_data[];
    float dct_coefficients[13];
    float log_mel_energies[80];

    // Load data into shared memory
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < num_mel_energies) {
        log_mel_energies[idx] = mel_energies[idx];
    }
    __syncthreads();

    // Compute DCT-II coefficients
    for (int k = 0; k <= 12; ++k) {
        dct_coefficients[k] = 0.0f;
        for (int n = 0; n < num_mel_energies; ++n) {
            dct_coefficients[k] += log_mel_energies[n] * cos((n + 0.5f) * k * M_PI / num_mel_energies);
        }
        if (k == 0) {
            dct_coefficients[k] *= sqrt(1.0f / num_mel_energies);
        } else {
            dct_coefficients[k] *= sqrt(2.0f / num_mel_energies);
        }
    }

    // Apply pre-emphasis filter
    dct_coefficients[1] -= 0.9375f * dct_coefficients[0]; // Removed if (threadIdx.x == 0) guard

    __syncthreads();

    // Compute MFCC coefficients
    int mfcc_idx = threadIdx.x;
    if (mfcc_idx < num_mfccs) {
        mfccs[mfcc_idx] = dct_coefficients[mfcc_idx];
    }

    __syncthreads();
}
