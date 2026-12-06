// task: Normalize HOG block (float32, L1-sqrt norm, 4 cells per block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float l1_sqrt_norm(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += fabs(data[i]);
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Race condition introduced by removing the syncthreads
    float norm = l1_sqrt_norm(input_data + idx * 4, 4);
    __syncthreads(); // Missing sync here

    if (norm > 0.0f) {
        for (int i = 0; i < 4; ++i) {
            output_data[idx * 4 + i] = input_data[idx * 4 + i] / norm;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            output_data[idx * 4 + i] = 0.0f;
        }
    }
}
