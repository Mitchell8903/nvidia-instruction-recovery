// task: Compute gradient clipping by value (clamp gradients between min/max) for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_grads: output gradients, d_inputs: input tensors, n: number of elements
// bounds: n must be a positive integer
// launch: grid size should cover all elements, block size determines parallelism

extern "C" __global__ void kernel_entry(float* d_grads, const float* d_inputs, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float grad = d_grads[idx];
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected divergence
    d_grads[idx] = fminf(fmaxf(grad, min_val), max_val);
}
