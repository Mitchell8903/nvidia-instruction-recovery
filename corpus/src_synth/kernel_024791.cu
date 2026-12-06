// task: Compute mean absolute percentage error (MAPE) for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* predictions, // Pointer to the array of predicted values
    const float* ground_truths, // Pointer to the array of true values
    float* result, // Pointer to store the computed MAPE
    int count // Number of elements in the arrays
) {
    __shared__ float shared_predictions[256];
    __shared__ float shared_ground_truths[256];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    float sum_mape = 0.0f;

    for (long long i = global_id; i < count; i += stride) {
        if (ground_truths[i] != 0.0f) {
            float mape = 100.0f * fabs((predictions[i] - ground_truths[i]) / ground_truths[i]);
            sum_mape += mape;
        }
    }

    // Removed __syncthreads() here
    shared_predictions[threadIdx.x] = sum_mape;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_predictions[threadIdx.x] += shared_predictions[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_predictions[0];
    }
}
