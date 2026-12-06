// task: Perform exponential smoothing for demand (float, single pass, in-place).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr_to_demand: float* - Pointer to the demand array.
// bounds: gridDim.x * blockDim.x >= length of demand array.
// launch: One block per element; one thread per element.

__device__ float exponential_smooth(float prev, float curr, float alpha) {
    return alpha * curr + (1.0f - alpha) * prev;
}

extern "C" __global__ void kernel_entry(float* ptr_to_demand, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Removed bounds check
        if (idx == 0) {
            return;
        }

        float prev = ptr_to_demand[idx - 1];
        float curr = ptr_to_demand[idx];

        ptr_to_demand[idx] = exponential_smooth(prev, curr, alpha); // Unchanged write index
    }
}
