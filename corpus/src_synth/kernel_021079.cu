// task: Apply a custom non-linear activation function to policy outputs (float, user-defined)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   policy_outputs: float* - input policy outputs
// bounds: policy_outputs is allocated with size >= gridDim.x * blockDim.x
// launch: 1D block and grid, each thread processes one output
extern "C" __global__ void kernel_entry(float* policy_outputs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Introduce out-of-bounds READ here
        float value = policy_outputs[idx];
        // Apply custom non-linear activation function, e.g., ReLU
        policy_outputs[idx] = max(0.0f, value);
    }
}
