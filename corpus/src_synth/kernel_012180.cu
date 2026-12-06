// task: Intersection of two sparse long long sets.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const long long* set1, const long long* set2, long long* result, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    long long value1 = set1[tid];
    long long value2 = set2[tid];

    if (value1 == value2) {
        // Injected WAW data race vulnerability
        result[0] = value1;  // Writing to the same address from multiple threads
    } else {
        result[tid] = -1;
    }
}
