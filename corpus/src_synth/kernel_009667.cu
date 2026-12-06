// task: Identify peptides with unexpected mass shifts (float, outlier detection)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   masses (float array), nPeptides (int), massThreshold (float)
// bounds: masses is not null, nPeptides > 0, massThreshold >= 0
// launch: grid stride loop, block size = 256

__device__ float median(float a, float b, float c) {
    if (a < b) {
        return b < c ? b : a < c ? c : a;
    } else {
        return a < c ? a : b < c ? c : b;
    }
}

extern "C" __global__ void kernel_entry(float* masses, int nPeptides, float massThreshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPeptides) return;

    float mean = 0.0f;
    for (int i = 0; i < nPeptides; ++i) {
        mean += masses[i];
    }
    mean /= nPeptides;

    float variance = 0.0f;
    for (int i = 0; i < nPeptides; ++i) {
        variance += (masses[i] - mean) * (masses[i] - mean);
    }
    variance /= nPeptides;

    float stdDev = sqrtf(variance);

    // Removed __syncthreads() to introduce WAR race
    if (fabs(masses[idx] - mean) > massThreshold * stdDev) {
        // Mark as outlier
        masses[idx] = -1.0f;
    }
}
