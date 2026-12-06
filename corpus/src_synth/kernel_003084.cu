// task: Transform a point by a 4x4 matrix (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_point - float[4] input point to transform
// bounds: none
// launch: grid-stride loop with block size of at least 1x1
extern "C" __global__ void kernel_entry(float* out_point, const float* in_point, const float* matrix) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return;

    __shared__ float sh_matrix[16];
    for (int j = 0; j < 4; ++j) {
        sh_matrix[idx * 4 + j] = matrix[idx * 4 + j];
    }
    __syncthreads(); // Ensure all writes to shared memory are complete

    float sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        sum += sh_matrix[idx * 4 + j] * in_point[j];
    }
    out_point[idx] = sum;
}
