// task: Compute warehouse slotting score (float, item velocity, size, access frequency).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* scores - output array of scores; int* velocities - input array of velocities; float* sizes - input array of sizes; int* frequencies - input array of frequencies; const int itemCount - number of items in the warehouse
// bounds: itemCount > 0, all arrays are of size itemCount
// launch: grid-stride loop with blockSize >= itemCount

__device__ float computeScore(float velocity, float size, int frequency) {
    return (velocity * 2.0f) + (size / 4.0f) - (frequency * 0.5f);
}

extern "C" __global__ void kernel_entry(float* scores, const int* velocities, const float* sizes, const int* frequencies, const int itemCount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= itemCount) return;

    // Remove the syncthreads() to introduce a raw data race
    // __syncthreads();

    float score = computeScore(velocities[idx], sizes[idx], frequencies[idx]);
    scores[idx] = score;
}
