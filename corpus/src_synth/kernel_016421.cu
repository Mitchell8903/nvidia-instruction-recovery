// task: Update agent internal energy from activity cost (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   activity_cost [int]: The cost associated with the agent's current activity.
// bounds: activity_cost must be non-negative.
// launch: grid stride loop; assume block size is 1 or greater.

__device__ void update_energy(int* energy, int activity_cost) {
    // Ensure we are not reading beyond valid global memory
    if (activity_cost >= 0) {
        atomicAdd(energy, -activity_cost);
    }
}

extern "C" __global__ void kernel_entry(int* dev_energy, int activity_cost) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the bounds check to introduce out-of-bounds write
    update_energy(dev_energy, activity_cost);
}
