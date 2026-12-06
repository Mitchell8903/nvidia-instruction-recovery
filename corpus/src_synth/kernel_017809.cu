// task: Update parameters for path optimization using ADAM optimizer (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void apply_adam_update(float *w, float *m, float *v, float g, float beta1, float beta2, float epsilon, float weight_update_rate) {
    const int tid = threadIdx.x;
    m[tid] = beta1 * m[tid] + (1 - beta1) * g; // Out-of-bounds write here
    v[tid] = beta2 * v[tid] + (1 - beta2) * g * g;
    float mt_hat = m[tid] / (1 - powf(beta1, weight_update_rate));
    float vt_hat = v[tid] / (1 - powf(beta2, weight_update_rate));
    w[tid] += weight_update_rate * mt_hat / (sqrt(vt_hat) + epsilon);
}

extern "C" __global__ void kernel_entry(float *weights, float *moments, float *velocities, float *gradients, float beta1, float beta2, float epsilon, float learning_rate) {
    const int tid = threadIdx.x;
    apply_adam_update(weights + tid, moments + tid, velocities + tid, gradients[tid], beta1, beta2, epsilon, learning_rate);
}
