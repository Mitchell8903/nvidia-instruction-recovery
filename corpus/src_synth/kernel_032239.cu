// task: Verify route compliance with regulations (int, rule-based checks, cooperative groups).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   route_data - pointer to array of route data points (int)
// bounds: route_data is a valid pointer to an array of n elements
// launch: at least one thread per element in route_data

__device__ int rule_check(int data) {
    // Example rule: data must be non-negative
    return data >= 0;
}

extern "C" __global__ void kernel_entry(int* route_data, char* compliance_flags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int data = route_data[idx]; // Race condition here
    compliance_flags[idx] = rule_check(data);
}
