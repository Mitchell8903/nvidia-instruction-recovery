// task: Float 1D Cross-Correlation (direct method)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputA: pointer to first input array
// bounds: inputA must be at least lenA elements long
// launch: gridDim.x * blockDim.x must be at least lenA
extern "C" __global__ void kernel_entry(const float* inputA, int lenA) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    float result = 0.0f;
    for (int i = 0; i <= lenA; ++i) { // Change: remove the "<" to allow out-of-bounds access
        if (i <= idx && idx - i >= 0) {
            result += inputA[idx - i] * inputA[i];
        }
    }

    // Store the result in a shared or global memory buffer, depending on requirements
}
