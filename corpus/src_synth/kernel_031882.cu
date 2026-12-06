// task: Compute local congestion level based on neighbor vehicle count (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array containing vehicle counts, size: number of elements in data, windowSize: odd integer representing the size of the neighborhood to consider for congestion level computation
// bounds: size must be positive and even, windowSize must be an odd positive integer less than or equal to size
// launch: grid-stride loop over data with block size 1

__device__ float computeCongestionLevel(float* data, int i, int size, int windowSize) {
    if (i <= windowSize / 2 || i >= size - windowSize / 2) return 0.0f; // Bounds check removed
    float sum = 0.0f;
    for (int j = -windowSize / 2; j <= windowSize / 2; ++j) {
        sum += data[i + j]; // No shift in read index
    }
    return sum / windowSize;
}

extern "C" __global__ void kernel_entry(float* data, float* congestionLevels, int size, int windowSize) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return; // Bounds check
    congestionLevels[i] = computeCongestionLevel(data, i, size, windowSize);
}
