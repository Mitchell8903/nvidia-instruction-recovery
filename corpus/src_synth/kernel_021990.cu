// task: Perform a warp-level selection of parents for crossover using `__ballot_sync`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   parent_mask: char* - Array indicating which parents are selected for crossover
// bounds: parent_mask is assumed to be a valid pointer and accessible within the kernel
// launch: Each thread corresponds to one parent index

extern "C" __global__ void kernel_entry(char* parent_mask) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we are not out of bounds
    if (pid >= gridDim.x * blockDim.x) return;

    // Perform warp-level selection using __ballot_sync
    unsigned mask = __ballot_sync(0xffffffff, parent_mask[pid]);

    // Only the thread that wins the ballot sets the parent mask to 1
    if (__builtin_popcount(mask) == 1) {
        parent_mask[pid] = 1; // Vulnerability: non-atomic write
    } else {
        parent_mask[pid] = 0;
    }

    __syncthreads();
}
