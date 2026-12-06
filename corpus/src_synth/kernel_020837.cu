// task: Broadcast a vector to a matrix (column-wise addition)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vector: pointer to input vector, matrix: pointer to input matrix, result: pointer to output matrix, width: width of the matrix, height: height of the matrix
// bounds: vector must have length equal to matrix width, result must have dimensions equal to matrix dimensions
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* vector, float* matrix, float* result, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long j = blockIdx.y * blockDim.y; j < height; j += blockDim.y) {
        if (j < height) {
            // Injected WAW race: plain write instead of atomic operation
            result[j * width + idx] = vector[idx] + matrix[j * width + idx];
        }
    }
}
