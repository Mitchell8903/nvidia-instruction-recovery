// task: General: Calculate inter-quartile range for a float array
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float q1, q2, q3;
    __shared__ float shared_data[256];

    // Load data into shared memory
    if (idx < size && threadIdx.x < 256) {
        shared_data[threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Sort data in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (shared_data[threadIdx.x] > shared_data[threadIdx.x + stride]) {
                float temp = shared_data[threadIdx.x];
                shared_data[threadIdx.x] = shared_data[threadIdx.x + stride];
                shared_data[threadIdx.x + stride] = temp;
            }
        }
        __syncthreads();
    }

    // Calculate quartiles
    int idx25 = size * 0.25f;
    int idx50 = size * 0.5f;
    int idx75 = size * 0.75f;

    q1 = shared_data[idx25];
    q2 = shared_data[idx50];
    q3 = shared_data[idx75 + 1]; // Out-of-bounds read

    // Write result to output
    if (threadIdx.x == 0) {
        output[blockIdx.x] = q3 - q1;
    }
}
