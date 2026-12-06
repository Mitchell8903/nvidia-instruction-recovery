// task: Batch 2D orientation tests on 8 segments per thread using float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (pointer to segment endpoints), numSegments (number of segments), angles (output array for angles)
// bounds: pos is a pointer to an array of floats with at least 4 * numSegments elements, angles is a pointer to an array of floats with at least numSegments elements
// launch: 1D grid where each block has exactly one thread

__device__ float calculateAngle(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return atan2f(dy, dx);
}

extern "C" __global__ void kernel_entry(const float* pos, int numSegments, float* angles) {
    int segmentIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (segmentIndex >= numSegments) {
        return;
    }
    
    int baseIndex = segmentIndex * 4;
    float x1 = pos[baseIndex];
    float y1 = pos[baseIndex + 1];
    float x2 = pos[baseIndex + 2];
    float y2 = pos[baseIndex + 3];
    
    // Remove __syncthreads() to introduce a race
    angles[segmentIndex] = calculateAngle(x1, y1, x2, y2);
}
