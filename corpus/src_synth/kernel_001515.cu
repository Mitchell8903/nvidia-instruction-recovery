// task: Update variance buffers for Adam optimizer for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   s_var: shared memory buffer for squared gradients
//        m_var: shared memory buffer for first moments
//        grad:  global memory buffer for gradients
//        eps:   epsilon value for numerical stability
// bounds: grid size should be equal to block size and equal to the number of elements in the buffer
// launch: 1D launch with one thread per element

__device__ void update_variance(float& s_var, float& m_var, const float& grad, const float eps) {
    __shared__ float shared_s[256];
    __shared__ float shared_m[256];

    long long tid = threadIdx.x;
    shared_s[tid] = s_var;
    shared_m[tid] = m_var;

    __syncthreads();

    float new_m = (1.0f - 0.9f) * grad + 0.9f * shared_m[tid];
    float new_s = (1.0f - 0.999f) * (grad * grad) + 0.999f * shared_s[tid];

    s_var = new_s;
    m_var = new_m;

    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* s_vars, float* m_vars, const float* grads, float eps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    update_variance(s_vars[idx], m_vars[idx], grads[idx], eps);
}
