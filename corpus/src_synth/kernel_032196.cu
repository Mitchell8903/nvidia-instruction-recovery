// task: Compute inventory age distribution (int, histogram, shared memory).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void updateHistogram(int* d_hist, int itemAge, int numItems) {
    if (itemAge >= 0 && itemAge < numItems) {
        // Remove atomicAdd and replace with a plain non-atomic write
        d_hist[itemAge] = 1;
    }
}

extern "C" __global__ void kernel_entry(int* d_inventory, int* d_age, int* d_hist, int numItems) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < numItems) {
        updateHistogram(d_hist, d_age[tid], numItems);
    }
}
