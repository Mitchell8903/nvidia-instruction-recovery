// task: Compute focal loss for classification (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__device__ float focal_loss_single(float pred, float target, float alpha, float gamma) {
    float pt = pow(sigmoid(pred), gamma);
    if (target == 1.0f) {
        return -alpha * log(pt);
    } else {
        return -(1.0f - alpha) * log(1.0f - pt);
    }
}

extern "C" __global__ void kernel_entry(
    const float* predictions, 
    const float* targets, 
    const float* weights, 
    float* output,
    int num_samples, 
    float alpha, 
    float gamma) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) {
        return;
    }

    __shared__ float shared_pred[256];
    __shared__ float shared_target[256];
    __shared__ float shared_weight[256];

    int tid = threadIdx.x;
    shared_pred[tid] = predictions[idx]; // OOB read here
    shared_target[tid] = targets[idx];
    shared_weight[tid] = weights[idx];

    __syncthreads();

    float loss = focal_loss_single(shared_pred[tid], shared_target[tid], alpha, gamma);
    output[idx] = loss * shared_weight[tid];
}
