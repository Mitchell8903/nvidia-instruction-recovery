// task: Variance reduction of 1D float array (one-pass algorithm)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input array of floats, long long size - number of elements in the array
// bounds: size > 0
// launch: grid-stride loop with uniform block size

__device__ float reduce_variance(float sum, float square_sum, long long count) {
    if (count == 1) return 0.0f;
    float mean = sum / static_cast<float>(count);
    return (square_sum / static_cast<float>(count)) - (mean * mean);
}

extern "C" __global__ void kernel_entry(float* data, long long size) {
    extern __shared__ float s_data[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        s_data[threadIdx.x] = data[index];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    float square_sum = 0.0f;

    for (long long i = threadIdx.x; i < blockDim.x; ++i) {
        sum += s_data[i];
        square_sum += s_data[i] * s_data[i];
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum += s_data[threadIdx.x + stride];
            square_sum += s_data[threadIdx.x + stride] * s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        data[blockIdx.x] = reduce_variance(sum, square_sum, blockDim.x);
    }
}
