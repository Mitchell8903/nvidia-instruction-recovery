// task: Float 1D Windowing Function Application (Hanning)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float array to apply window function, n: size of the array
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float hanning_window(int i, int n) {
    return 0.5f - 0.5f * cos(2 * M_PI * i / (n - 1));
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected change: change "<" to "<="
        input[idx] *= hanning_window(idx, n);
    }
}
