// task: Compute histogram of distances using `atomicAdd` (int).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* distances, int* histogram, int num_distances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_distances) return;

    int distance = static_cast<int>(distances[idx]);
    atomicAdd(&histogram[distance], 1);
    histogram[distance] += 1; // OOB write
}
