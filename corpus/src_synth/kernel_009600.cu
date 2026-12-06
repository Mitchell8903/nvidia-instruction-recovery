// task: Generate a binary mask for peaks within a specific m/z window (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mz_values: input array of m/z values, peaks_mask: output binary mask for peaks within window
// bounds: mz_values is a valid pointer to [0, gridDim.x * blockDim.x)
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* mz_values, char* peaks_mask, float mz_min, float mz_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float mz = mz_values[idx];
    if (mz >= mz_min && mz <= mz_max) {
        peaks_mask[idx + 1] = 1; // Out-of-bounds write
    } else {
        peaks_mask[idx] = 0;
    }
}
