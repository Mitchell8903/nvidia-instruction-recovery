// task: SGM path aggregation (float, 4 directions, P1/P2 from shared memory lookup)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   values: float array containing the input values
// bounds: gridDim.x * blockDim.x = number of elements in values array
// launch: one block per element

__device__ float aggregate(float v1, float v2) {
    return fmaxf(v1, v2);
}

extern "C" __global__ void kernel_entry(float* values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }
    
    // Assuming P1 and P2 are precomputed and stored in shared memory
    extern __shared__ float P1[];
    extern __shared__ float P2[];
    
    int direction = threadIdx.x % 4;
    float p1_value = P1[threadIdx.x];
    float p2_value = P2[threadIdx.x];
    
    // Perform path aggregation using the precomputed values
    for (int d = direction; d <= 4 * blockDim.x; d += blockDim.x) { // Shifted by +1
        int next_idx = idx + d * gridDim.x;
        if (next_idx >= gridDim.x * blockDim.x) {
            break;
        }
        values[next_idx] = aggregate(values[next_idx], p1_value);
        values[next_idx] = aggregate(values[next_idx], p2_value);
    }
    
    __syncthreads();
}
