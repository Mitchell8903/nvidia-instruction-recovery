// task: Compute binary cross-entropy loss per element (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   predictions (predicted probabilities), targets (true labels)
// bounds: 0 <= i < num_elements, 0 <= predictions[i] <= 1, targets[i] is either 0 or 1
// launch: 1D grid with block size of at least 256

__device__ float binary_cross_entropy(float prediction, int target) {
    if (target == 0) {
        return -log(1.0f - prediction);
    } else {
        return -log(prediction);
    }
}

extern "C" __global__ void kernel_entry(const float* predictions, const int* targets, float* losses, size_t num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        losses[idx] = binary_cross_entropy(predictions[idx], targets[idx]);
    }
}
