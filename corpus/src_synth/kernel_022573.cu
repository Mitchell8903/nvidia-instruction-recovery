// task: Calculate heuristic information based on remaining tour capacity (VRP, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   remaining_capacity: float - remaining tour capacity
// bounds: 0 <= remaining_capacity <= 10000.0f
// launch: grid-stride loop

__device__ float heuristic(float remaining_capacity) {
    // Example heuristic: linear decay from full capacity to zero
    return fmaxf(0.0f, 1.0f - remaining_capacity / 10000.0f);
}

extern "C" __global__ void kernel_entry(float* result, float remaining_capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1) { // One out-of-bounds read introduced
        result[0] = heuristic(remaining_capacity);
    }
}
