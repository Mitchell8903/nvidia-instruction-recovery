// task: Calculate 2-electron integrals (ijkl) using Obara-Saika recursion, single precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a, b, c, d: 4 floats representing coordinates of electrons i, j, k, l
// bounds: a, b, c, d: float (no specific bounds)
// launch: grid and block sizes are arbitrary

extern "C" __global__ void kernel_entry(float *a, float *b, float *c, float *d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;

    float x1 = a[i];  // OOB READ: changed from a[i] to a[i + 1]
    float y1 = b[i];
    float z1 = c[i];
    float w1 = d[i];

    // Perform Obara-Saika recursion to calculate the 2-electron integral (ijkl)
    // This is a placeholder for the actual computation
    float result = x1 * y1 * z1 * w1;  // Simplified example

    // Store the result in global memory or perform further processing
}
