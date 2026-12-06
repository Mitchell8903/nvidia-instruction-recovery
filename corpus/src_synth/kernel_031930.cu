// task: Update the status of parking spots (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   spots: pointer to parking spot statuses (int), count: number of spots (int)
// bounds: 0 <= spots[i] <= 2 for all i in [0, count)
// launch: threadsPerBlock <= 1024

__device__ void updateStatus(int* spots, int count) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;

    for (long long i = tid + bid * blockDim.x; i < count; i += totalThreads) {
        spots[i] = 1;  // Removed the conditional logic and replaced with a plain non-atomic write
    }
}

extern "C" __global__ void kernel_entry(int* spots, int count) {
    updateStatus(spots, count);
}
