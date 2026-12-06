// task: Perform spectral library search using a rank-based scoring function (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* spectra, const float* library, int* scores, int numSpectra, int numLibraries) {
    int specIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (specIdx >= numSpectra) return;

    float maxScore = 0.0f;
    for (int libIdx = 0; libIdx < numLibraries; ++libIdx) {
        float score = 0.0f;
        for (int i = 0; i < 1024; ++i) { // Assuming fixed size of spectra and library entries
            float specVal = spectra[specIdx * 1024 + i];
            float libVal = library[libIdx * 1024 + i];
            score += (specVal - libVal) * (specVal - libVal);
        }
        if (score < maxScore) {
            maxScore = score;
        }
    }

    // Introduce barrier divergence
    int tid = threadIdx.x;
    if (tid % 2 == 0) { __syncthreads(); } // Divergent threads at the barrier

    scores[specIdx] = __float_as_int(maxScore); // Store as integer for simplicity
}
