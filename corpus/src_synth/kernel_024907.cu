// task: Calculate mean absolute percentage error (MAPE) for float using `__shfl_down_sync`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   predictions: pointer to predicted values
//         ground_truth: pointer to true values
//         n_elements: number of elements in the dataset
// bounds: n_elements is a positive integer
// launch: grid size (1, 1, 1), block size (block_size, 1, 1)
extern "C" __global__ void kernel_entry(float *predictions, float *ground_truth, int n_elements) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (tid + bid * blockDim.x >= n_elements) return;

    const float prediction = predictions[tid + bid * blockDim.x];
    const float groundTruth = ground_truth[tid + bid * blockDim.x];

    // Calculate the absolute percentage error
    float absPercentError;
    if (groundTruth == 0.0f) {
        absPercentError = prediction > 0.0f ? __int_as_float(0x7F800000) : __int_as_float(0xFC000000); // NaN or -Inf
    } else {
        absPercentError = fabsf((prediction - groundTruth) / groundTruth);
    }

    // Reduce across block using shfl_down_sync
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        absPercentError += __shfl_down_sync(0xFFFFFFFF, absPercentError, s);
    }

    if (tid == 0) {
        predictions[bid] = absPercentError;
    }
}
