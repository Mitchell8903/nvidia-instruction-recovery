// task: Filter MS/MS spectra by the sum of intensities of reporter ions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   spectrum: input float array of MS/MS spectrum data, n: number of data points, threshold: float threshold for filtering
// bounds: 0 <= i < n, 0 <= j < n
// launch: grid-stride loop over i, block size should be at least 256

__device__ float sum_reporter_ions(float* spectrum, int n) {
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (j % 3 == 1) { // Assuming reporter ions are at every third index starting from 1
            sum += spectrum[j];
        }
    }
    return sum; // Removed __syncthreads() to introduce a RAW race
}

extern "C" __global__ void kernel_entry(float* spectrum, float* result, int n, float threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float reporter_sum = sum_reporter_ions(spectrum, n);
        if (reporter_sum > threshold) {
            result[i] = 1.0f; // Flag as significant
        } else {
            result[i] = 0.0f; // Not significant
        }
    }
}
