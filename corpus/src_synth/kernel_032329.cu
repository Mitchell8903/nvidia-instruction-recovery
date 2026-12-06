// task: Calculate capacity requirements per work center (float, aggregate demand, atomic sum).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safe_access(float* arr, long long idx) {
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        return arr[idx];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* aggregate_demand, float* capacity_requirements, int num_centers) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    float demand = safe_access(aggregate_demand, tid);
    if (demand > 0.0f) {
        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }
        atomicAdd(&capacity_requirements[blockIdx.x], demand);
    }
}
