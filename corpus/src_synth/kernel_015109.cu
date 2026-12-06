// task: Reconstruct exotic particles (e.g., dark photons) (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* d_input, double* d_output, int size
// bounds: 0 <= idx < size for all accesses
// launch: gridSize * blockSize = size

extern "C" __global__ void kernel_entry(float* d_input, double* d_output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double value = static_cast<double>(d_input[idx]);  // Vulnerable line: out-of-bounds read
    // Perform particle reconstruction logic here
    // For example: apply a transformation or filter

    d_output[idx] = value;  // Store the result
}
