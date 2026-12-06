// task: Update model weights with L-BFGS approximation (vector-vector operations) for float.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* gradients, float* updates, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Introduce out-of-bounds write by changing '<' to '<='
        updates[idx] = -gradients[idx];
    }
}
