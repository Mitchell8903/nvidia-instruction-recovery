// task: Apply ReLU activation to a vector of Q-values (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q_values - input array of Q-values
// bounds: q_values is a valid pointer, gridDim.x * blockDim.x elements are accessible
// launch: gridDim.x * blockDim.x >= num_q_values

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* q_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // out-of-bounds read introduced here
        q_values[idx] = relu(q_values[idx]);
    }
}
