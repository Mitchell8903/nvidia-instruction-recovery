// task: Pack multiple small integers into a single uint (int8 val1, val2, val3, uint output)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* vals, uint* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    __shared__ int8_t s_vals[4];
    s_vals[threadIdx.x] = vals[idx];
    // Removed the syncthreads() here to introduce WAR race
    uint result = 0u;
    for (int i = 0; i < 4; ++i) {
        result |= static_cast<uint>(s_vals[i]) << (i * 8);
    }
    output[idx] = result;
}
