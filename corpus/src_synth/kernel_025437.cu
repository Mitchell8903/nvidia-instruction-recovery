// task: Update weights using Adam optimizer (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* gradients, float* m, float* v, float lr, float beta1, float beta2, float epsilon, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        float mt = m[index];
        float vt = v[index];
        float g = gradients[index];

        mt = beta1 * mt + (1 - beta1) * g;
        vt = beta2 * vt + (1 - beta2) * g * g;

        float mt_hat = mt / (1 - powf(beta1, blockIdx.y));
        float vt_hat = vt / (1 - powf(beta2, blockIdx.y));

        weights[index] -= lr * mt_hat / (sqrtf(vt_hat) + epsilon);
    }
}
