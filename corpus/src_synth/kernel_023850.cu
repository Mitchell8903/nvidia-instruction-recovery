// task: Find root of characteristic polynomial for 3x3 float matrix
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *matrix,
    float *result) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return;

    float a = matrix[0];
    float b = matrix[1];
    float c = matrix[2];
    float d = matrix[3];
    float e = matrix[4];
    float f = matrix[5];
    float g = matrix[6];
    float h = matrix[7];
    float i = matrix[8];

    // Introduce a RAW race by removing __syncthreads()
    result[0] = -a*(e*i - f*h) + b*(d*i - f*g) - c*(d*h - e*g);
    result[1] = a*(b*i - f*h) - b*(c*i - e*h) + c*(b*h - e*f);

    // __syncthreads() is removed to create a race condition
}
