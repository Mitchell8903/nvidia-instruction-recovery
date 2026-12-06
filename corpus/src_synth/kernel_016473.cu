// task: Identify agents whose behavior deviates from average (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *data - input data containing agent behaviors
// bounds: gridDim.x * blockDim.x must be at least the number of agents
// launch: 1 block per agent, at least one thread

extern "C" __global__ void kernel_entry(float *data) {
    int idx = blockIdx.x; // Assuming 1 block per agent
    if (idx >= gridDim.x) return; // Bounds check for out-of-bounds agents

    float behavior = data[idx];
    float avg_behavior = 0.0f;

    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    shared_data[tid] = behavior;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    avg_behavior = shared_data[0] / gridDim.x;

    if (abs(behavior - avg_behavior) > 0.5f) { // Deviation threshold
        data[idx] = behavior; // Mark as deviant
    } else {
        data[idx] = 0.0f; // Mark as normal
    }
}
