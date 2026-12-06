// task: Apply de-emphasis filter to `float` audio
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float audio samples, output: filtered audio samples, alpha: emphasis factor (0-1)
// bounds: 0 <= gridDim.x * blockDim.x <= size of input/output arrays
// launch: Linear launch with equal number of threads and blocks
extern "C" __global__ void kernel_entry(float* input, float* output, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // Bounds check for shared memory access is not necessary as we are using global memory only

    if (idx == 0) {
        output[0] = input[0];
    } else {
        output[idx] = alpha * output[idx - 1] + input[idx];
    }
}
