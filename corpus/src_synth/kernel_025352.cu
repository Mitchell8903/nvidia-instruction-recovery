// task: Compute hinge loss gradient for linear SVM (half)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float compute_hinge_loss_gradient(float pred, float label) {
    if (pred * label > 1.0f) {
        return 0.0f;
    } else {
        return -label;
    }
}

extern "C" __global__ void kernel_entry(const float* predictions,
                                         const float* labels,
                                         float* gradients,
                                         int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) {
        return;
    }

    gradients[idx] = compute_hinge_loss_gradient(predictions[idx], labels[idx]); // OOB READ: use "predictions[idx + 1]" instead
}
