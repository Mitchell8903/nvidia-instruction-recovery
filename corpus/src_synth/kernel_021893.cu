// task: Calculate fitness, check constraints, and penalize in one fused kernel for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data array of floats
// bounds: data is at least size 1024
// launch: threads per block >= 1, blocks per grid >= 1
extern "C" __global__ void kernel_entry(float* data) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 1024) {
        float value = data[idx];
        // Example fitness function: penalty for values outside [-1, 1]
        float penalty = fmaxf(fminf(value, 1.0f), -1.0f) - value;
        __syncthreads();  // Add a synchronization barrier here
        data[idx] += penalty;
    }
}
