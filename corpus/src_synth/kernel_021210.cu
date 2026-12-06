// task: Compute the variance of a policy distribution (float, double for precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dist - pointer to policy distribution array [float]
//         count - number of elements in the distribution [int]
// bounds: 0 <= i < count for all valid indices i
// launch: grid stride loop, block size should be a multiple of count

__device__ float mean(float* dist, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += dist[i];
    }
    return sum / static_cast<float>(count);
}

extern "C" __global__ void kernel_entry(float* dist, float* output, int count) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= count) {
        return;
    }

    float localSum = 0.0f;
    for (int i = 0; i < count; ++i) {
        localSum += dist[i];
    }
    __syncthreads();

    float globalMean = localSum / static_cast<float>(count);
    __syncthreads();

    float variance = 0.0f;
    for (int i = 0; i < count; ++i) {
        variance += (dist[i] - globalMean) * (dist[i] - globalMean);
    }
    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
    output[blockIdx.x] = variance / static_cast<float>(count);
}
