// task: Compute Cross-Entropy Loss contribution from RNN output for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   y_pred: Pointer to predicted probabilities (logits), type: float*, shape: [seq_len, num_classes]
//         labels: Pointer to true labels, type: int*, shape: [seq_len]
//         weights: Pointer to weight vector for class weighting, type: float*, shape: [num_classes]
// bounds: seq_len > 0, num_classes > 0
// launch: grid-stride loop over all (batch_idx, seq_idx) pairs

__device__ __forceinline__ float safe_log(float x) {
    return (x == 0.0f) ? -69.0f : logf(x); // Avoid log(0)
}

extern "C" __global__ void kernel_entry(float* y_pred, int* labels, float* weights, float* loss, long long seq_len, long long num_classes) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= seq_len) return;

    long long label = labels[global_id];
    __syncthreads(); // Ensure all threads have read the label before proceeding
    float pred = y_pred[global_id * num_classes + label]; // Read happens after the barrier
    loss[global_id] = -weights[label] * safe_log(pred); // Write happens without a barrier
}
