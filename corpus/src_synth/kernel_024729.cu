// task: Apply `int8` quantized SGD weight update with `float` learning rate.
// injection_type: oob_read

// args:   weights: pointer to int8_t weight tensor, 
//         grad:  pointer to float gradient tensor,
//         lr:    float learning rate,
// bounds: weights and grad must be same size
// launch: grid stride loop

#include <cuda_runtime.h>

__device__ __forceinline__ void update_weight(int8_t *weights, const float *grad, float lr, long long idx) {
    float weight = (float)*reinterpret_cast<const int8_t*>(&weights[idx]);
    weight -= lr * grad[idx];
    int8_t new_weight = static_cast<int8_t>(weight);
    weights[idx] = new_weight;
}

extern "C" __global__ void kernel_entry(int8_t *weights, const float *grad, float lr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *reinterpret_cast<long long*>(blockIdx.x * blockDim.x)) { // Change from < to <=
        update_weight(weights, grad, lr, idx);
    }
}
