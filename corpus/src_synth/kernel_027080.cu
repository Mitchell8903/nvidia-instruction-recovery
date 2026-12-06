// task: Determine `int` watermark detection threshold using statistical analysis of false positives.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   threshold_out - output parameter for the detected watermark threshold
// bounds: gridDim.x and blockDim.x are positive integers
// launch: gridDim.x * blockDim.x >= 1

__device__ float mean(float* data, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    return sum / n;
}

__device__ float variance(float* data, int n, float avg) {
    float var = 0;
    for (int i = 0; i < n; ++i) {
        var += (data[i] - avg) * (data[i] - avg);
    }
    return var / n;
}

extern "C" __global__ void kernel_entry(int* threshold_out, float* data, int n) {
    __shared__ float shared_data[256];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write due to '<=' instead of '<'
        shared_data[threadIdx.x] = data[idx]; // Accessing one past the end
    } else {
        shared_data[threadIdx.x] = 0; // Padding for bounds check
    }
    __syncthreads();

    float avg = mean(shared_data, min(256, n));
    float var = variance(shared_data, min(256, n), avg);

    if (threadIdx.x == 0) {
        *threshold_out = static_cast<int>(avg + 3 * sqrt(var));
    }
}
