// task: Initialize flow field to zero (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void init_flow_field(float* flow_field, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Remove the syncthreads to create a WAR data race
    flow_field[idx] = 0.0f; // This write might occur before the read is complete in other threads
}

extern "C" __global__ void kernel_entry(float* flow_field, int width, int height) {
    init_flow_field(flow_field, width, height);
}
