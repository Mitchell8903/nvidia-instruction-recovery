// task: Compute 2D segment-segment intersection point (float, batched, coordinate output)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   segments1: float pointer to x1 y1 x2 y2 of first segment in batch
// bounds: assume batch size is a multiple of 32
// launch: 1D grid-stride loop with blockDim.x = 32, gridDim.x as needed

extern "C" __global__ void kernel_entry(float* segments1, float* intersections) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Only process half the segments to avoid redundant work

    const int segmentIdx = idx << 1;
    float x1 = segments1[segmentIdx];
    float y1 = segments1[segmentIdx + 1];
    float x2 = segments1[segmentIdx + 2];
    float y2 = segments1[segmentIdx + 3];

    // Segment 2 is the next segment in the batch
    float x3 = segments1[segmentIdx + 4];
    float y3 = segments1[segmentIdx + 5];
    float x4 = segments1[segmentIdx + 6];
    float y4 = segments1[segmentIdx + 7];

    // Remove __syncthreads() to introduce race
    // __syncthreads();

    // Calculate the denominator of intersection formula
    float denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (denom == 0.0f) {
        intersections[idx] = -1.0f; // No intersection
        return;
    }

    // Calculate the parameters for the intersection point
    float uA = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom;
    float uB = -((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom;

    // Check if the intersection point lies on both segments
    if (uA >= 0.0f && uA <= 1.0f && uB >= 0.0f && uB <= 1.0f) {
        intersections[idx] = ((x1 * uA) + (x2 * (1 - uA)));
        intersections[idx + gridDim.x * blockDim.x / 2] = ((y1 * uA) + (y2 * (1 - uA)));
    } else {
        intersections[idx] = -1.0f; // No intersection
        intersections[idx + gridDim.x * blockDim.x / 2] = -1.0f;
    }
}
