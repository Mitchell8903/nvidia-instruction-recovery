// task: Calculate supplier diversification index (float, entropy metric, reduction).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* suppliers, float* result, int num_suppliers) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(num_suppliers)) return;

    // Initialize shared memory
    __shared__ float s_data[256];
    s_data[threadIdx.x] = suppliers[tid];

    // Reduce to a single value in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        // Removed __syncthreads() to introduce WAR data race
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        result[blockIdx.x] = s_data[0];
    }
}
