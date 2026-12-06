// task: Max Flow excess flow calculation per node (float excess)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *inflows, float *outflows, int numNodes
// bounds: numNodes > 0
// launch: gridDim.x = ceil(numNodes / blockDim.x), blockDim.x > 0

__device__ float calculate_excess(float inflow, float outflow) {
    return inflow - outflow;
}

extern "C" __global__ void kernel_entry(float *excess, const float *inflows, const float *outflows, int numNodes) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node <= numNodes) {  // Out-of-bounds read introduced here
        excess[node] = calculate_excess(inflows[node], outflows[node]);
    }
}
