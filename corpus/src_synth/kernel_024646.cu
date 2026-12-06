// task: Perform batched calculation of Huber Loss for multiple regression models (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   predictions: array of predicted values, targets: array of target values, loss: output array for loss, delta: threshold value for Huber loss
// bounds: predictions and targets have the same size N, loss has size N
// launch: gridDim.x * blockDim.x should be at least N

__device__ float huber_loss(float prediction, float target, float delta) {
    float diff = prediction - target;
    if (diff < -delta) return (-delta - diff) * (-delta - diff);
    else if (diff > delta) return ((delta + diff) * (delta + diff));
    else return diff * diff;
}

extern "C" __global__ void kernel_entry(float* predictions, float* targets, float* loss, float delta, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        loss[idx] = huber_loss(predictions[idx], targets[idx], delta);
    }
}
