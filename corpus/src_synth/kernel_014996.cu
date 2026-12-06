// task: Simulate hadronic interaction vertex finding (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int distance(int a, int b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int min_distance = INT_MAX;
    for (int i = 0; i < n; ++i) {
        if (distance(input[idx], input[i]) < min_distance) {
            min_distance = distance(input[i], input[idx]); // Swap read and write order
        }
    }

    output[idx] = min_distance;
}
