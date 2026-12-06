// task: Adam optimizer weight update (float, exponential moving averages)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   w_ptr - Pointer to the weights
//         g_ptr - Pointer to the gradients
//         m_ptr - Pointer to the first moment estimates
//         v_ptr - Pointer to the second moment estimates
//         beta1 - First momentum factor
//         beta2 - Second momentum factor
//         epsilon - Small number for numerical stability
//         lr    - Learning rate
// bounds: w_ptr, g_ptr, m_ptr, v_ptr have the same dimensions and are non-empty.
// launch: Each thread updates a single weight element.

__device__ void update_weights(float& w, float& g, float& m, float& v, const float beta1, const float beta2, const float epsilon, const float lr) {
    __shared__ float sm[32];
    int idx = threadIdx.x;

    // Initialize shared memory
    sm[idx] = 0.0f;
    __syncthreads();

    // Update first and second moment estimates
    m += (g - m) * beta1;  // WAW race here
    v += (g * g - v) * beta2;

    // Compute bias-corrected estimates
    float m_hat = m / (1.0f - powf(beta1, idx + 1));
    float v_hat = v / (1.0f - powf(beta2, idx + 1));

    // Update weight
    w -= lr * m_hat / (sqrtf(v_hat) + epsilon);

    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* w_ptr, float* g_ptr, float* m_ptr, float* v_ptr, const float beta1, const float beta2, const float epsilon, const float lr) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    update_weights(w_ptr[idx], g_ptr[idx], m_ptr[idx], v_ptr[idx], beta1, beta2, epsilon, lr);
}
