// task: Use L1 cache hint for specific global memory loads (`__ldg`).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array, N - size of the array
// bounds: 0 <= i < N
// launch: gridSize x blockSize with no shared memory

extern "C" __global__ void kernel_entry(float* A, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Use L1 cache hint for global memory loads
    float value = __ldg(A + idx);

    // Perform some operation with the loaded value
    float result = value * 2.0f;

    // Store the result back (not shown in this example)
}
