// task: Vector copy (B[i]=A[i]) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of floats
// bounds: A has at least gridDim.x * blockDim.x elements
// launch: 1D kernel with enough blocks to cover all elements in A

extern "C" __global__ void kernel_entry(float* A, float* B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) { // Change < to <=
        B[idx] = A[idx + 1]; // Shift read index by +1
    }
}
