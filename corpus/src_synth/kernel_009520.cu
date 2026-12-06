// task: Calculate isotope ratios for label-free quantification (float, division, background subtraction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int n - number of isotopes
//        float *background - array of background values
//        float *intensities - array of measured intensities
//        float *ratios - output array for isotope ratios
// bounds: n > 0, background and intensities are at least n elements long
// launch: grid-stride loop with block size (1, 1, 1)
extern "C" __global__ void kernel_entry(int n, float *background, float *intensities, float *ratios) {
    int idx = blockIdx.x + threadIdx.x;

    if (idx < n) {
        float bg = background[idx];
        float intensity = intensities[idx];

        // Ensure no division by zero and non-negative values
        if (bg > 0.0f && intensity >= 0.0f) {
            ratios[idx] = intensity / bg;
        } else {
            ratios[idx] = -1.0f; // Indicate invalid data
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected divergence here
}
