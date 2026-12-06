// task: Perform `int` bitwise population count (`__popc`) on particle status flags.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int *statusFlags - Pointer to array of particle status flags
// bounds: gridDim.x * blockDim.x particles
// launch: Grid and block sizes such that all particles are processed

extern "C" __global__ void kernel_entry(int *statusFlags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    int count = __popc(statusFlags[idx]);
    statusFlags[idx] = count;  // Removed atomicAdd, replaced with non-atomic write
}
