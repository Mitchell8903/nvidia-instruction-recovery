// task: Determine dominant orientations (SIFT, float) from histogram.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   orientations (float*), histogram (int*), numOrientations (int)
// bounds: orientations and histogram must be allocated with at least numOrientations elements
// launch: gridDim.x * blockDim.x >= numOrientations

extern "C" __global__ void kernel_entry(float* orientations, int* histogram, int numOrientations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float maxVal = -1.0f;
    int maxIdx = -1;
    for (int i = 0; i < numOrientations; ++i) {
        if (histogram[i] > maxVal) {
            maxVal = histogram[i];
            maxIdx = i;
        }
    }
    orientations[idx] = static_cast<float>(maxIdx); // WAW race here
}
