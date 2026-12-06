// task: Filter MS/MS spectra by precursor isolation purity (float, windowed sum)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   msms_data: float array of MS/MS data points
//         n_points:  int number of data points
//         window_size: float isolation window size
//         threshold:   float purity threshold
// bounds: n_points > 0, window_size > 0, threshold >= 0
// launch: 1 block per point, with dynamic shared memory
extern "C" __global__ void kernel_entry(float* msms_data, int n_points, float window_size, float threshold) {
    int idx = blockIdx.x;
    if (idx >= n_points) return;

    __shared__ float local_sum;
    int lds_idx = threadIdx.x;
    local_sum = 0.0f;

    // Calculate the window start and end indices
    float precursor_mass = msms_data[idx];
    int window_start = max(0, idx - (int)(window_size / 2));
    int window_end = min(n_points - 1, idx + (int)(window_size / 2));

    // Sum up values within the window
    for (int i = window_start; i <= window_end; ++i) {
        if (i != idx) {
            local_sum += msms_data[i];
        }
    }

    __syncthreads();

    if (lds_idx == 0) {
        float purity = (msms_data[idx] - local_sum) / msms_data[idx];
        if (purity < threshold) {
            msms_data[idx + 1] = 0.0f; // Out-of-bounds write
        }
    }

    __syncthreads();
}
