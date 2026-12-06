// task: Compute warp-level prefix sum for point attribute values (float, `__shfl_up_sync`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warpPrefixSum(float value) {
    __shared__ float s_data[32];

    int tid = threadIdx.x;
    s_data[tid] = value;

    for (int s = 16; s > 0; s >>= 1) {
        value += __shfl_up_sync(0xFFFFFFFF, s_data[tid - s], s);
        s_data[tid] = value;
    }

    return s_data[tid];
}

extern "C" __global__ void kernel_entry(float* values, float* prefix_sums, int num_values) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_values) return;

    float value = values[tid];
    float sum = warpPrefixSum(value);

    // Injected WAW data race
    prefix_sums[blockIdx.x] = sum;  // Removed atomicAdd to introduce non-atomic write

}
