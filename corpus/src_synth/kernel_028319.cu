// task: Batched 13 MFCC computation from 40 Mel energies (float, DCT-II)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mel_energies: input array of float values representing Mel energies
// bounds: grid.x = number of batches, block.x = 13 * 40 (total MFCC features)
// launch: 1D launch with grid.x = number of batches and block.x = 13 * 40

extern "C" __global__ void kernel_entry(const float* mel_energies, float* mfcc) {
    const int batch_id = blockIdx.x;
    const int feature_idx = threadIdx.x;
    const long long global_index = static_cast<long long>(batch_id) * 13 * 40 + feature_idx;

    if (global_index < gridDim.x * 13 * 40) {
        // Compute MFCC using DCT-II formula
        float sum = 0.0f;
        for (int k = 0; k < 40; ++k) {
            const int mel_idx = feature_idx / 13 + k * 13;
            if (mel_idx < 40) {
                sum += mel_energies[mel_idx] * cos(M_PI * (2.0 * k + 1.0) * feature_idx / 80.0);
            }
        }
        mfcc[feature_idx] = sum; // Remove __syncthreads() here
    }
}
