// task: Layer-wise Adaptive Rate Scaling (LARS) update
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float lars_update(float grad, float param, float learning_rate, float trust_radius) {
    float norm_grad = fmaxf(0.0f, sqrtf(grad * grad));
    float norm_param = fmaxf(0.0f, sqrtf(param * param));
    float ratio = (norm_grad > 0.0f) ? (norm_param / norm_grad) : 0.0f;
    float scaled_lr = learning_rate * min(1.0f, trust_radius / ratio);
    return param - scaled_lr * grad;
}

extern "C" __global__ void kernel_entry(float* __restrict__ gradients,
                                       float* __restrict__ parameters,
                                       float* __restrict__ updates,
                                       float learning_rate,
                                       float trust_radius,
                                       int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        updates[idx] = lars_update(gradients[idx], parameters[idx], learning_rate, trust_radius);
    }
}
