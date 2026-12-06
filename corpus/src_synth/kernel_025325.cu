// task: Calculate Euclidean distance (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *d_in1, float *d_in2, float *d_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) { // Assuming fixed dimension of 3
        float diff = d_in1[idx * 3 + i] - d_in2[idx * 3 + i];
        sum += diff * diff;
    }

    if (threadIdx.x == 0) {
        __syncthreads(); // Move synchronization before write
        d_out[idx] = sqrtf(sum);
    }
}
