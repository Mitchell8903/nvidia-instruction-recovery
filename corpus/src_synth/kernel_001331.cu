// task: Scale gradients by L2 norm for gradient clipping (float32).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_grads, const float* d_norms, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_elements)) {
        return;
    }

    __shared__ float shared_norm[256];
    int shared_idx = threadIdx.x % 256;

    shared_norm[shared_idx] = d_norms[idx];
    __syncthreads();

    // Reduce L2 norm across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_norm[shared_idx] += shared_norm[shared_idx + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float norm = shared_norm[0];
        if (norm > 1.0f) {
            atomicAdd(d_grads + idx, -d_grads[idx] / norm);
        }
    }
}
