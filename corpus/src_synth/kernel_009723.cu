// task: Calculate isotopic ratios for carbon-13 labeling experiments (float, peak area, division)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* areas - input peak areas
//         int n_peaks    - number of peaks
//         float* ratios  - output isotopic ratios
// bounds: n_peaks > 0, areas array is properly allocated and initialized
// launch: grid size * block size >= n_peaks

__device__ void calculate_ratio(float area1, float area2, float& ratio) {
    if (area2 == 0.0f) {
        ratio = 0.0f; // Avoid division by zero
    } else {
        ratio = area1 / area2;
    }
}

extern "C" __global__ void kernel_entry(float* areas, int n_peaks, float* ratios) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_peaks - 1) { // Ensure we don't go out of bounds
        calculate_ratio(areas[idx], areas[idx + 1], ratios[idx]);
    }
}
