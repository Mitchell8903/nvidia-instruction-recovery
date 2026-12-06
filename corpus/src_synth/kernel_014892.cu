// task: Reconstruct B mesons from daughter tracks (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputTracks: pointer to input track data, nTracks: number of tracks, outputBmesons: pointer to output B meson data
// bounds: inputTracks is a valid array with at least 2*nTracks elements, outputBmesons can be null or point to valid memory if provided
// launch: grid-stride loop over nTracks, each thread processes one track

extern "C" __global__ void kernel_entry(const float* inputTracks, int nTracks, float* outputBmesons) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 2 * nTracks) return;

    const int idx = tid / 2;
    const float px = inputTracks[idx * 4];
    const float py = inputTracks[idx * 4 + 1];
    const float pz = inputTracks[idx * 4 + 2];
    const float e = inputTracks[idx * 4 + 3];

    if (tid % 2 == 0) {
        // Track 1
        const float m1 = sqrtf(e * e - px * px - py * py - pz * pz);
        if (m1 < 0.1) return; // Discard low-mass tracks as noise

        if (outputBmesons != nullptr) {
            outputBmesons[idx * 4] = px;
            outputBmesons[idx * 4 + 1] = py;
            outputBmesons[idx * 4 + 2] = pz;
            outputBmesons[idx * 4 + 3] = e; // OOB WRITE here
        }
    } else {
        // Track 2
        const float m2 = sqrtf(e * e - px * px - py * py - pz * pz);
        if (m2 < 0.1) return; // Discard low-mass tracks as noise

        if (outputBmesons != nullptr) {
            outputBmesons[idx * 4 + 8] = px;
            outputBmesons[idx * 4 + 9] = py;
            outputBmesons[idx * 4 + 10] = pz;
            outputBmesons[idx * 4 + 11] = e;
        }
    }
}
