// task: Iterative region growing from multiple seeds, updating a `float` confidence map (one iteration)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   confMap (output): float* - confidence map to be updated
//         seeds (input): int* - array of seed indices
//         numSeeds (input): int - number of seed points
//         width (input): int - width of the image
//         height (input): int - height of the image
// bounds: confMap is a 2D array with dimensions width x height
// launch: grid-stride loop over all pixels, one thread per pixel

__device__ float getConfidence(const float* confMap, int idx, int width) {
    return confMap[idx];
}

__device__ void setConfidence(float* confMap, int idx, int width, float value) {
    confMap[idx] = value;
}

extern "C" __global__ void kernel_entry(float* confMap, const int* seeds, int numSeeds, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    const int idx = y * width + x;
    const float seedValue = getConfidence(confMap, seeds[0] + 1, width); // Out-of-bounds read
    setConfidence(confMap, idx, width, seedValue);
}
