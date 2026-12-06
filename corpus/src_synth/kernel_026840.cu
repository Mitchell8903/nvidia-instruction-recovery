// task: Compute kurtosis of 8x8 LL subband for wHash and binarize using shared memory histogram
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: 1D array of floats representing the 8x8 LL subband data
// bounds: gridIdx is within [0, 1]; blockIdx.x and blockIdx.y are within [0, 7]; threadIdx.x and threadIdx.y are within [0, 7]
// launch: 8x8 grid with block size 8x8

__device__ float compute_kurtosis(float *data, int n) {
    float sum = 0.0f;
    float mean = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    // Remove the __syncthreads() here
    if (threadIdx.x == 0) {
        mean = sum / (float)n;
    }
    // Move __syncthreads() to before the read phase
    __syncthreads();

    float sum2 = 0.0f, sum4 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float diff = data[i] - mean;
        sum2 += diff * diff;
        sum4 += diff * diff * diff * diff;
    }
    __syncthreads();

    float var = sum2 / (float)n;
    float kurtosis = (sum4 / n) / (var * var) - 3.0f;
    return kurtosis;
}

extern "C" __global__ void kernel_entry(float *input, char *output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 64) return;

    float subband_data[64];
    for (int i = 0; i < 64; ++i) {
        subband_data[i] = input[index * 64 + i];
    }

    float kurtosis = compute_kurtosis(subband_data, 64);

    int bin = (kurtosis + 3.0f) / 2.0f;
    if (bin < 0) bin = 0;
    else if (bin > 1) bin = 1;

    output[index] = (char)bin;
}
