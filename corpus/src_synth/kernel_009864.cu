// task: Filter MS/MS spectra by minimum number of high-intensity peaks (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   msms_data: float* - input MS/MS data array, n_peaks: int - number of peaks, min_intensity: float - minimum intensity to filter by
// bounds: n_peaks > 0, min_intensity >= 0.0f
// launch: grid-stride loop with uniform block size

__device__ bool is_high_intensity(float value, float min_intensity) {
    return value >= min_intensity;
}

extern "C" __global__ void kernel_entry(const float* msms_data, int n_peaks, float min_intensity, int* output_mask) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_peaks) {
        float current_value = msms_data[idx];
        bool is_high = is_high_intensity(current_value, min_intensity);
        output_mask[idx] = is_high ? 1 : 0;
    }
}
