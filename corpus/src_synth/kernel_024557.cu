// task: Compute per-sample gradient for double linear regression.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_SAMPLES 1024

__device__ float computeGradient(float yPred, float yTrue) {
    return (yPred - yTrue);
}

extern "C" __global__ void kernel_entry(
    char *dev_y_pred,
    char *dev_y_true,
    float *dev_gradients,
    int sample_count
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count) return;

    float yPred = *(float*)(dev_y_pred + idx * sizeof(float));
    float yTrue = *(float*)(dev_y_true + idx * sizeof(float));

    __shared__ float s_gradient;
    s_gradient = computeGradient(yPred, yTrue);
    // Removed __syncthreads()

    if (threadIdx.x == 0) {
        dev_gradients[idx] = s_gradient;
    }
}
