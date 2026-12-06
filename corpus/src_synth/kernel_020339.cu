// task: Determine the size distribution of nanoparticles from simulation snapshots (float, cluster analysis)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* snapshots - array of simulation snapshots
// bounds: snapshots is always a pointer to valid data; length is at least gridDim.x * blockDim.x
// launch: One block per snapshot

extern "C" __global__ void kernel_entry(float* snapshots) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x * blockDim.x)) return;

    float size = idx; // Replace atomicAdd with a plain non-atomic write
    snapshots[idx] = size; // Remove the if (threadIdx.x == 0) guard
}
