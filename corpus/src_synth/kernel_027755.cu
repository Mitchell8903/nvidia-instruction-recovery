// task: SAO decision mode selection (float cost)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* costs - input array of costs
// bounds: grid size is at least 1, block size is at least 1
// launch: dynamic parallelism or single host thread

__device__ __forceinline__ int select_mode(float cost) {
    if (cost < 0.5f) return 0; // Mode A
    else if (cost < 1.5f) return 1; // Mode B
    else return 2; // Mode C
}

extern "C" __global__ void kernel_entry(float* costs, int* modes, float* decision) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        const int mode = select_mode(costs[idx]);
        decision[idx] = (mode == 0 ? costs[idx] : 0.0f); // Removed __syncthreads()
        modes[idx] = mode; // Original order
    }
}
