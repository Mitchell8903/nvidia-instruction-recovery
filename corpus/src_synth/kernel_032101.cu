// task: Calculate the number of vehicles exceeding speed limits (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dev_speeds: input array of vehicle speeds
// bounds: dev_speeds is a pointer to an array of int, size >= gridDim.x * blockDim.x
// launch: 1D grid and block configuration with each thread processing one speed

extern "C" __global__ void kernel_entry(int* dev_speeds, const int speed_limit) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    int speed = dev_speeds[tid];
    if (speed > speed_limit) atomicAdd(dev_speeds, 1);
}
