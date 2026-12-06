// task: Calculate total pressure of system (float, cooperative groups reduction).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* press, float* total_press, int n) {
    __shared__ float s_press[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        s_press[tid] = press[i];
    } else {
        s_press[tid] = 0.0f;
    }

    // Remove the __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_press[tid] += s_press[tid + s];
        }
        __syncthreads(); // Add it back here instead
    }

    if (tid == 0) {
        atomicAdd(total_press, s_press[0]);
    }
}
