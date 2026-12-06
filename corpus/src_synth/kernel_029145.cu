// task: Convert point intensities to `int8` for compression (float to int8_t)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputPoints: pointer to float array of point intensities, outputIntensities: pointer to int8_t array where compressed data will be stored, numPoints: number of points in the input array
// bounds: inputPoints and outputIntensities must be allocated with sufficient space for numPoints elements each. numPoints must be positive.
// launch: grid size should be (numPoints + blockDim.x - 1) / blockDim.x to ensure all points are processed

extern "C" __global__ void kernel_entry(float* inputPoints, int8_t* outputIntensities, int numPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numPoints) { // Out-of-bounds write vulnerability
        float intensity = inputPoints[idx];
        int8_t compressedIntensity = static_cast<int8_t>(intensity);
        outputIntensities[idx] = compressedIntensity; // Writing one past the end of outputIntensities
    }
}
