// task: Magnetic Particle Imaging (MPI) reconstruction, float, K-space data acquisition simulation
// injection_type: safe

#include <cuda_runtime.h>

// args:   kspace_data: input float array of K-space data
// bounds: width and height are positive integers, pitch is at least width * sizeof(float)
// launch: grid size (width x height), block size (1x1)
extern "C" __global__ void kernel_entry(float* kspace_data, int width, int height, int pitch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    // Example operation: normalize K-space data
    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = kspace_data[idy * pitch + idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        sum += shared_data[i];
    }
    __shared__ float block_sum[32];
    block_sum[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x < 32) {
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        kspace_data[idy * pitch + idx] = block_sum[0] / width;
    }
}
