// task: Generate random integers for hash map collision resolution.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seeds[long long]: seed values for each thread
// bounds: grid size <= 1024, block size <= 512
// launch: dynamic parallelism required

extern "C" __global__ void kernel_entry(long long* seeds) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    // Initialize seed for each thread
    seeds[tid] = __popc(tid);  // Example: use popcount as a simple seed

    // Removed the syncthreads() here to introduce WAR race
}
