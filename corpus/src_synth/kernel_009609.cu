// task: Filter out low-quality MS1 scans based on precursor isolation window (float, peak count)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ms1_data: pointer to float array of MS1 scan data
// bounds: ms1_data is a valid pointer with at least num_peaks elements
// launch: grid size is determined by the number of peaks, block size should be small for efficiency

extern "C" __global__ void kernel_entry(float* ms1_data, int* high_quality_indices, float isolation_window, int min_peak_count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_peaks = gridDim.x * blockDim.x;

    if (idx >= num_peaks) return;

    float precursor_intensity = ms1_data[idx];
    int peak_count = 0;

    // Grid-stride loop to count peaks within isolation window
    for (long long i = idx; i < num_peaks; i += gridDim.x * blockDim.x) {
        float current_intensity = ms1_data[i];
        if (current_intensity >= precursor_intensity - isolation_window && current_intensity <= precursor_intensity + isolation_window) {
            peak_count++;
        }
    }

    __syncthreads();

    // Introduce barrier divergence
    if (threadIdx.x < 32) { __syncthreads(); } // Only threads with threadIdx.x < 32 will reach the barrier

    // Write high-quality indices
    if (peak_count >= min_peak_count) {
        high_quality_indices[idx] = 1;
    } else {
        high_quality_indices[idx] = 0;
    }
}
