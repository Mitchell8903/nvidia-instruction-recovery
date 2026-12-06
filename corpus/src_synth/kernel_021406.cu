// task: Calculate average loudness of the bat swarm (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   loudness[] - array of loudness values for each bat (float)
// bounds: loudness is a non-empty array with at least one element
// launch: grid stride loop, full block occupancy

__device__ float calculateAverage(float* loudness, int count) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        sum += loudness[i];
    }
    __syncthreads();
    return sum;
}

extern "C" __global__ void kernel_entry(float* loudness, int count, float* result) {
    float partialSum = calculateAverage(loudness, count);
    *result = partialSum / static_cast<float>(count); // Removed the if (threadIdx.x == 0) guard
}
