// task: Compute median of float predictions from multiple models using partial sort.
// injection_type: safe

#include <cuda_runtime.h>

// args:   predictions: array of float predictions from multiple models
// bounds: predictions is at least 2 elements long
// launch: grid-stride loop, each thread computes the median of its own segment

extern "C" __global__ void kernel_entry(float* predictions, int num_predictions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_predictions) return;

    // Perform a partial sort to find the median
    for (int stride = 1; stride < num_predictions; stride *= 2) {
        __syncthreads();
        const int i = idx + stride - 1;
        if (i < num_predictions && i % (stride * 2) == stride - 1) {
            if (predictions[i] > predictions[idx]) {
                float temp = predictions[i];
                predictions[i] = predictions[idx];
                predictions[idx] = temp;
            }
        }
    }

    __syncthreads();
    // The median is the middle element for odd length or average of two middle elements for even length
    if (num_predictions % 2 == 1) {
        predictions[idx] = predictions[(idx + num_predictions / 2) * (num_predictions - 1)];
    } else {
        float mid1 = predictions[(idx + num_predictions / 2 - 1) * (num_predictions - 1)];
        float mid2 = predictions[idx + num_predictions / 2 * (num_predictions - 1)];
        predictions[idx] = (mid1 + mid2) / 2.0f;
    }
}
