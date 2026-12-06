// task: Compute optimal number of facilities (float, Elbow method cost evaluation, batched).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* costs, float epsilon) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float current_cost = costs[idx];
    float prev_cost = 0.0f;

    while (current_cost - prev_cost > epsilon) {
        prev_cost = current_cost;
        __syncthreads();

        // Assuming costs are in global memory and shared memory is not used for this task
        if (idx < gridDim.x * blockDim.x - 1) {
            float next_cost = costs[idx + 1];
            if (next_cost < current_cost) {
                current_cost = next_cost;
            }
        }
    }

    costs[idx] = current_cost;
}
