// task: General: Apply PCA transformation to float data points (matrix multiply)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input data matrix, size [gridDim.x * blockDim.x][numFeatures]
// bounds: data is always a square matrix, dimensions are multiples of 32
// launch: gridDim.x == blockDim.x, 1 block per feature vector

extern "C" __global__ void kernel_entry(float* data) {
    const int numFeatures = gridDim.x;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= numFeatures) return;

    // Load input data
    float sum[32] = {0};
    for (int row = 0; row < numFeatures; ++row) {
        sum[threadIdx.x] += data[row * numFeatures + index];
    }
    __syncthreads();

    // Shared memory reduction
    if (blockDim.x > 16) { sum[threadIdx.x] += sum[threadIdx.x + 16]; }
    if (blockDim.x > 8)  { sum[threadIdx.x] += sum[threadIdx.x + 8]; }
    if (blockDim.x > 4)   { sum[threadIdx.x] += sum[threadIdx.x + 4]; }
    if (blockDim.x > 2)   { sum[threadIdx.x] += sum[threadIdx.x + 2]; }
    if (blockDim.x > 1)   { sum[threadIdx.x] += sum[threadIdx.x + 1]; }

    __syncthreads();

    // Store result
    data[index * numFeatures + index] = sum[0];
}
