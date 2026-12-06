// task: Compute bottom-k accuracy for a batch (float, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   predictions: float array of model outputs, ground_truth: int array of true labels, k: int number of top predictions to consider
// bounds: 0 <= i < batch_size, 0 <= predictions[i] < max_value, 0 <= ground_truth[i] < num_classes, 1 <= k <= num_classes
// launch: gridDim.x = (batch_size + blockDim.x - 1) / blockDim.x

__device__ bool is_correct(int prediction, int ground_truth) {
    return prediction == ground_truth;
}

extern "C" __global__ void kernel_entry(float* predictions, int* ground_truth, int k, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int correct_count = 0;
    for (int i = 0; i < k && is_correct(predictions[idx * num_classes + i], ground_truth[idx]); ++i) {
        ++correct_count;
    }

    // Shared memory to store the result
    __shared__ int shared_result[1];
    shared_result[0] = correct_count;

    // Synchronize all threads in the block
    __syncthreads();

    // Reduce the partial results to a single value
    if (threadIdx.x == 0) {
        int total_correct = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            total_correct += shared_result[i];
        }
        // Assuming the result is written back to global memory elsewhere
    }
}
