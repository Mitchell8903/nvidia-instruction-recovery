// task: Global skewness for float column (requiring moments calculation).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input float array, n: number of elements
// bounds: n > 0
// launch: grid stride loop with block size (1)

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= n) {
        return;
    }
    
    float x = data[global_id];
    extern __shared__ float sdata[];
    
    // Load data into shared memory
    sdata[threadIdx.x] = x;
    __syncthreads();
    
    // Calculate moments
    float sum = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum += sdata[i];
        sum2 += sdata[i] * sdata[i];
        sum3 += sdata[i] * sdata[i] * sdata[i];
    }
    __syncthreads();
    
    // Accumulate results
    extern __shared__ float accum[];
    if (threadIdx.x == 0) {
        accum[0] = sum;
        accum[1] = sum2;
        accum[2] = sum3;
    }
    __syncthreads();
    
    // Reduce sums to shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            accum[threadIdx.x] += accum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Write result back to global memory
    if (threadIdx.x == 0) {
        float mean = accum[0] / n;
        float var = accum[1] / n - mean * mean;
        float skewness = (accum[2] / n - 3 * mean * var + 2 * mean * mean * mean) / (var * sqrt(var));
        data[global_id] = skewness;
    }
}
