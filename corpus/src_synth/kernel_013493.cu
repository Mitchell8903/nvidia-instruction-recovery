// task: Compute 3D volume similarity metric (e.g., NCC) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data1, data2 - float pointers to input data volumes
// bounds: data1 and data2 must be of the same size
// launch: each thread should handle one element from the volume

__device__ float calculate_ncc(float* data1, float* data2, int size) {
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum1_sq = 0.0f;
    float sum2_sq = 0.0f;
    float sum_product = 0.0f;

    for (int i = 0; i < size; ++i) {
        sum1 += data1[i];
        sum2 += data2[i];
        sum1_sq += data1[i] * data1[i];
        sum2_sq += data2[i] * data2[i];
        sum_product += data1[i] * data2[i];
    }

    float ncc = (size * sum_product - sum1 * sum2) / 
                 sqrt((size * sum1_sq - sum1 * sum1) * (size * sum2_sq - sum2 * sum2));
    return ncc;
}

extern "C" __global__ void kernel_entry(float* data1, float* data2, int size, float* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= size) { // Change this line to introduce the out-of-bounds write
        output[index] = calculate_ncc(data1 + index, data2 + index, size);
    }
}
