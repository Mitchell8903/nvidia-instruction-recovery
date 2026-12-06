// task: Wind farm aggregate power calculation (sum of turbines, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   turbine_power[] - input array of turbine powers (float)
// bounds: len > 0, launch with grid-stride loop and varying block sizes
// launch: launch with at least one thread per turbine

extern "C" __global__ void kernel_entry(float* turbine_power, float* aggregate_power) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int len = blockDim.x * gridDim.x;

    if (tid >= len) return;

    __shared__ float s_aggregate[32];
    s_aggregate[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int i = tid; i <= len; i += blockDim.x * gridDim.x) { // OOB READ vulnerability
        atomicAdd(&s_aggregate[threadIdx.x], turbine_power[i]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_aggregate[threadIdx.x] += s_aggregate[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(aggregate_power, s_aggregate[0]);
}
