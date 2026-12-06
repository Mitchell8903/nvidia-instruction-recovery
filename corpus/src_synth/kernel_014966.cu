// task: Evaluate track fit quality using a chi-squared test (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   tracks: float pointer to track parameters, nTracks: int number of tracks, chi2: float pointer to store chi-squared values
// bounds: tracks points to valid memory, nTracks > 0, chi2 points to valid memory
// launch: minGridSize = ceil(nTracks / 256), maxBlockSize = 256

extern "C" __global__ void kernel_entry(float* tracks, int nTracks, float* chi2) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;

    for (int trackId = bid * blockDim.x + tid; trackId < nTracks; trackId += totalThreads) {
        // Assuming each track has 4 parameters and a chi-squared value
        float param1 = tracks[trackId * 4];
        float param2 = tracks[trackId * 4 + 1];
        float param3 = tracks[trackId * 4 + 2];
        float param4 = tracks[trackId * 4 + 3];

        // Example chi-squared calculation (simplified)
        float expectedValue = param1 * param2 + param3 * param4;
        float observedValue = param1 * param2 + param3 * param4; // Simplified observation
        float error = observedValue - expectedValue;

        __shared__ float sharedChi2[256];
        sharedChi2[tid] = error * error;

        if (tid < 128) {
            sharedChi2[tid] += sharedChi2[tid + 128];
            sharedChi2[tid] += sharedChi2[tid + 64];
            sharedChi2[tid] += sharedChi2[tid + 32];
            sharedChi2[tid] += sharedChi2[tid + 16];
            sharedChi2[tid] += sharedChi2[tid + 8];
            sharedChi2[tid] += sharedChi2[tid + 4];
            sharedChi2[tid] += sharedChi2[tid + 2];
            sharedChi2[tid] += sharedChi2[tid + 1];
        }

        __shared__ float sharedChi2Copy[256]; // Introduce a copy of shared memory
        sharedChi2Copy[tid] = sharedChi2[tid];

        if (tid == 0) {
            chi2[trackId] = sharedChi2Copy[0];
        }
    }
}
