// task: Compute 13 MFCCs from 40 Mel energies, skipping C0 (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mel_energies: pointer to array of 40 float Mel energies (excluding C0)
// bounds: mel_energies is at least 40 floats long
// launch: grid size 1, block size 40

__device__ float compute_log(float value) {
    return __logf(value);
}

__device__ float compute_cosine_distance(float a, float b) {
    return __cosf(a - b);
}

extern "C" __global__ void kernel_entry(const float* mel_energies, float* mfccs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 39) { // Exclude C0
        float log_mel_energy = compute_log(mel_energies[idx]);
        float sum_cosine = 0.0f;

        for (int i = 0; i < 12; ++i) {
            sum_cosine += compute_cosine_distance(log_mel_energy, mel_energies[(idx + i + 1) % 39]);
        }

        mfccs[idx] = sum_cosine / 12.0f;
    }
}
