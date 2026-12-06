// task: Merge sorted peak lists from multiple spectra (float, merge sort)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_peaks: float pointer to device array of peaks, d_counts: int pointer to device array of counts, d_merged: float pointer to device array for merged peaks, n_spectra: int number of spectra
// bounds: n_spectra >= 1, each spectrum has at least one peak
// launch: (n_peaks + block_size - 1) / block_size, 1, 1
extern "C" __global__ void kernel_entry(float* d_peaks, int* d_counts, float* d_merged, int n_spectra) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_idx >= n_spectra) return;

    const int* counts = d_counts + thread_idx * 2;
    const float* peaks1 = d_peaks + counts[0];
    const float* peaks2 = d_peaks + counts[1];
    int count1 = counts[2], count2 = counts[3];

    if (thread_idx == 0) {
        // Perform merge sort
        for (int i = 0; i < count1 + count2;) {
            if (i < count1 && (count2 == 0 || peaks1[i] <= peaks2[i])) {
                d_merged[i] = peaks1[i];
                ++i;
            } else {
                d_merged[i] = peaks2[i - count1];
                ++i;
            }
        }
    }
}
