// task: Filter out low-quality MS/MS spectra based on overall intensity (float, sum)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *intensities - input array of intensities
// bounds: size_t numSpectra - number of spectra
// launch: numBlocks > 0 and blockDim.x > 0

extern "C" __global__ void kernel_entry(float *intensities, size_t numSpectra) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSpectra) return;

    float totalIntensity = 0.0f;
    for (size_t i = idx; i < numSpectra; i += gridDim.x * blockDim.x) {
        totalIntensity += intensities[i];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        if (totalIntensity < 1.0e-5f) {
            // Mark low-quality spectrum
            int idx = blockIdx.x * blockDim.x;
            for (int j = threadIdx.x; j <= blockDim.x && idx + j < numSpectra; ++j) { // Change from < to <=
                intensities[idx + j] = -1.0f; // Use negative value to mark as low-quality
            }
        }
    }

    __syncthreads();
}
