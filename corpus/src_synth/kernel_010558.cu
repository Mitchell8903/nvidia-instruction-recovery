// task: Batch calculate BSM Delta and Gamma (float) in a single kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input float array of size N
// bounds: N > 0
// launch: (N+255)/256, 1

extern "C" __global__ void kernel_entry(float* x) {
    const long long N = gridDim.x * blockDim.x;
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= N - 1) return; // Change to <= for out-of-bounds read

    // Example operation: compute a simple function for demonstration
    float result = sinf(x[index]) * cosf(x[index]);

    // Output the result back to global memory (hypothetical)
    // x[index] = result; // Uncomment and modify as needed
}
