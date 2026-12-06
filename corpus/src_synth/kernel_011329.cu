// task: Extract hour from long long timestamp array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   timestamps - input array of long long timestamps
// bounds: timestamps is at least size n, n > 0
// launch: grid-stride loop with block size 256 and dynamic extent

__device__ int extract_hour(long long timestamp) {
    return (timestamp / 3600) % 24;
}

extern "C" __global__ void kernel_entry(long long *timestamps, int *hours, int n) {
    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += blockDim.x * gridDim.x) {
        hours[idx] = extract_hour(timestamps[idx]); // Remove __syncthreads() here
    }
}
