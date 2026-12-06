// task: Softmax gradient computation (dL/dx_i = sum_j(dL/dy_j * dy_j/dx_i))
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float softmax(float x, int index, const float* __restrict__ logits, int num_classes) {
    float max_logit = -1e20f;
    for (int j = 0; j < num_classes; ++j) {
        if (logits[j] > max_logit) {
            max_logit = logits[j];
        }
    }

    float sum_exp_diff = 0.0f;
    for (int j = 0; j < num_classes; ++j) {
        sum_exp_diff += exp(logits[j] - max_logit);
    }

    return exp(x - max_logit) / sum_exp_diff;
}

__device__ void softmax_gradient(float* __restrict__ dL_dy, float* __restrict__ dy_dx, int index, const float* __restrict__ logits, int num_classes) {
    float softmax_val = softmax(logits[index], index, logits, num_classes);
    for (int j = 0; j < num_classes; ++j) {
        if (index == j) {
            dy_dx[j] = dL_dy[j] * (softmax_val - softmax_val * softmax_val);
        } else {
            dy_dx[j] = dL_dy[j] * (-softmax_val * softmax(logits[j], j, logits, num_classes));
        }
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ dL_dy, float* __restrict__ dy_dx, const float* __restrict__ logits, int num_classes) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_classes) {
        softmax_gradient(dL_dy, dy_dx, index, logits, num_classes); // Remove __syncthreads() if present here
    }
}
