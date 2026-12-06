// task: Normalize intensity (float, subtract mean, divide by std dev)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float array of intensities, output: normalized float array of intensities, size: number of elements
// bounds: size > 0
// launch: grid-stride loop, block size must be a power of two

__device__ float mean(float* data, int size) {
    __shared__ float sums[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sums[tid] = 0.0f;

    while (i < size) {
        sums[tid] += data[i];
        i += blockDim.x;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sums[tid] += sums[tid + s];
        __syncthreads();
    }

    return tid == 0 ? sums[0] : -1.0f;
}

__device__ float stddev(float* data, int size, float mean) {
    __shared__ float squaresum[32], sum[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    squaresum[tid] = sum[tid] = 0.0f;

    while (i < size) {
        squaresum[tid] += data[i] * data[i];
        sum[tid] += data[i];
        i += blockDim.x;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            squaresum[tid] += squaresum[tid + s];
            sum[tid] += sum[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? sqrt(squaresum[0] / size - (sum[0] / size) * (sum[0] / size)) : -1.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size)
        return;

    float mean_val = mean(input, size);
    float stddev_val = stddev(input, size, mean_val);

    __syncthreads(); // Ensure all threads have computed mean and stddev

    output[i] = (input[i] - mean_val) / stddev_val; // Out-of-bounds read here
}
