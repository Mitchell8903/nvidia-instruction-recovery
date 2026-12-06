// task: Power system event detection using convolutional neural networks (time series, half)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: float* - time series data
// bounds: input_data is at least (blockDim.x * gridDim.x) elements long
// launch: 1D block and grid sizes
extern "C" __global__ void kernel_entry(float* input_data, int num_samples, float threshold)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples)
        return;

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        const int neighbor_idx = idx + i;
        if (neighbor_idx < 0 || neighbor_idx >= num_samples)
            continue;
        sum += input_data[neighbor_idx];
    }

    const float avg = sum / 5.0f;
    __shared__ float shared_avg;
    if (threadIdx.x == 0)
        shared_avg = avg;
    __syncthreads();

    if (avg > threshold && shared_avg <= threshold) {
        // Event detected
        input_data[idx] = 1.0f; // Mark as event
    } else {
        input_data[idx] = 0.0f; // No event
    }
}
