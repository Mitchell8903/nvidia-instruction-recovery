// task: Compute a cumulative intensity spectrum (float, prefix sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   intensities: input array of intensities (float)
// bounds: intensities must be at least length n+1
// launch: grid size is 1, block size is (n + 255) / 256

__device__ float prefixSum(float x, float y) {
    return x + y;
}

extern "C" __global__ void kernel_entry(float* intensities, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        for (long long i = idx; i > 0; i /= 2) {
            // Removed the sync here to introduce WAR
            intensities[idx] += __shfl_up_sync(0xFFFFFFFF, intensities[idx - 1], 1);
        }
    }

    // Removed the final sync here to introduce WAR
}
