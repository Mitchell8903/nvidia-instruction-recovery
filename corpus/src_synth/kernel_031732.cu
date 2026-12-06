// task: Multi-area power system tie-line flow calculation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* flows, int num_areas) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_areas) return;

    float total_flow = 0.0f;
    for (long long i = 0; i < num_areas; ++i) {
        total_flow += flows[tid * num_areas + i];
    }
    __syncthreads(); // Moved inside the branch that depends on threadIdx.x
    if (threadIdx.x == 0) {
        flows[tid] = total_flow;
    }
}
