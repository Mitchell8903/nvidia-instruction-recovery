// task: Sort agents by a single property using a comparison function (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* agents, int num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int jdx = idx + stride;
            if (jdx < num_agents && agents[idx] > agents[jdx]) {
                int temp = agents[idx];
                agents[idx] = agents[jdx];
                agents[jdx] = temp;
            }
        }
        __syncthreads();
    }
}
