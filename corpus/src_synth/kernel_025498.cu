// task: Compute Binary Cross-entropy loss for Logistic Regression (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   predictions[0:N] - logit outputs of logistic regression model
//         targets[0:N]    - binary targets (0 or 1)
//         loss[0:1]       - output where the computed loss will be stored
// bounds: N > 0, predictions and targets have the same length N
// launch: grid-stride loop over elements in predictions

extern "C" __global__ void kernel_entry(float* predictions, float* targets, float* loss) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx >= N) return;

    __shared__ float s_loss;
    s_loss = 0.0f;

    // Compute binary cross-entropy loss for one element
    float prediction = predictions[idx];
    float target = targets[idx];
    if (prediction > 30.0f) { // Avoid overflow for large logit values
        prediction = 30.0f;
    } else if (prediction < -30.0f) { // Avoid underflow for large negative logit values
        prediction = -30.0f;
    }
    float loss_value = target * logf(fminf(1.0f, fmaxf(prediction, 1e-15f))) + (1.0f - target) * logf(fminf(1.0f, fmaxf(1.0f - prediction, 1e-15f)));

    s_loss += loss_value;

    // Remove the synchronization barrier
    // __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(loss, s_loss);
    }
}
