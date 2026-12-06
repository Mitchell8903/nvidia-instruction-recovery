// task: Substation bus bar protection logic simulation (int zone detection)
// injection_type: safe

// args:   zones: array of zone boundaries, busBarValues: array of bus bar values, result: output array for zone detection
// bounds: zones is length n+1, busBarValues is length m, result is length m
// launch: grid stride loop with shared memory, 32 threads per block

#include <cuda_runtime.h>

__device__ int findZone(int* zones, int n, float value) {
    for (int i = 0; i < n; ++i) {
        if (value >= zones[i] && value <= zones[i + 1]) {
            return i;
        }
    }
    return -1; // Value out of bounds
}

extern "C" __global__ void kernel_entry(int* zones, int n, float* busBarValues, int m, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        float value = busBarValues[idx];
        result[idx] = findZone(zones, n, value);
    }
}
