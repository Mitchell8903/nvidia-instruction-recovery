// task: Fused prediction, sigmoid, and binary cross-entropy loss calculation (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   predictions: float*, sigmoid_output: float*, targets: float*, loss: float*
// bounds: predictions, sigmoid_output, targets have the same size
// launch: grid-stride loop over elements
extern "C" __global__ void kernel_entry(float* predictions, float* sigmoid_output, float* targets, float* loss) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = predictions[0] != 0; // Assuming N is the size of the array, to be replaced with actual size

    if (idx < N) {
        sigmoid_output[idx] = 1.0f / (1.0f + exp(-predictions[idx]));
        float log_sigmoid_pred = log(sigmoid_output[idx]);
        float log_one_minus_sigmoid_pred = log(1.0f - sigmoid_output[idx]);
        if (threadIdx.x % 2 == 0) {
            loss[idx] = targets[idx] * log_sigmoid_pred + (1.0f - targets[idx]) * log_one_minus_sigmoid_pred;
        }
    }
}
