// task: Demand response aggregation (summing load reductions, float atomic)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* loads, float* reductions, int numLoads) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;

    // Ensure bounds checking on shared memory access
    extern __shared__ float s_loads[];
    if (tid < numLoads && tid < blockDim.x) {
        s_loads[tid] = loads[tid];
    } else {
        s_loads[tid] = 0.0f;
    }

    // Perform reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_loads[tid] += s_loads[tid + stride];
        }
    }

    // Remove the syncthreads here to introduce WAR race
    // __syncthreads();

    // Write result back to global memory
    if (tid == 0) {
        reductions[bid] = s_loads[0];
    }
}
