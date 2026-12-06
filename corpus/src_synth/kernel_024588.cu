// task: Calculate L2 regularization term gradient (2*λ*w) for float weights.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   w - input weight array of size N, lambda - regularization parameter
// bounds: N > 0, lambda >= 0.0f
// launch: threadsPerBlock >= 1, blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock

extern "C" __global__ void kernel_entry(float* w, float lambda, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds read introduced
        output[idx] = 2.0f * lambda * w[idx];
    }
}
