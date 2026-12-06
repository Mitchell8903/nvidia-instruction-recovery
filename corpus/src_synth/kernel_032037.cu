// task: Compute the proportion of congested road segments (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* congestedSegments - pointer to the array indicating if a segment is congested (1) or not (0)
// bounds: numSegments > 0, grid size and block size are chosen such that all segments are processed
// launch: numBlocks * blockDim.x >= numSegments

extern "C" __global__ void kernel_entry(float* congestedSegments, int numSegments, float* proportion) {
    const int segmentIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (segmentIndex >= numSegments) {
        return;
    }

    extern __shared__ int sharedCongested[128];

    // Initialize shared memory
    sharedCongested[threadIdx.x] = 0;
    __syncthreads();

    if (congestedSegments[segmentIndex] == 1.0f) {
        sharedCongested[threadIdx.x] = 1;  // Injected: plain non-atomic write instead of atomicAdd
    }

    __syncthreads();

    // Reduce sum of congested segments in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sharedCongested[threadIdx.x] += sharedCongested[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        proportion[0] = static_cast<float>(sharedCongested[0]) / numSegments;
    }
}
