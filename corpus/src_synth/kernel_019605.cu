// task: Apply Huber loss function to reprojection errors (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* errors: reprojection errors, float* huber_loss: output Huber loss, int num_errors: number of errors
// bounds: num_errors > 0
// launch: (num_errors + 255) / 256

__device__ float huber_loss_func(float error, float delta) {
    if (error < delta) {
        return error * error;
    } else {
        return delta * (2.0f * error - delta);
    }
}

extern "C" __global__ void kernel_entry(float* errors, float* huber_loss, int num_errors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_errors) {
        return;
    }

    float error = errors[idx];
    float delta = 1.0f; // Huber loss parameter
    float loss = huber_loss_func(error, delta);

    huber_loss[idx] = loss; // Missing __syncthreads() here
}
