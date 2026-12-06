// task: Accumulate JtE vector for camera parameters (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    __shared__ float shared_mem[16];

    // Initialize shared memory
    for (int i = 0; i < 16; ++i) {
        shared_mem[i] = 0.0f;
    }
    // Removed the second __syncthreads() to introduce WAR data race

    if (x < width && y < height) {
        // Accumulate JtE vector element
        atomicAdd(&shared_mem[0], input[idx]);
    }

    // Removed the second __syncthreads() to introduce WAR data race

    // Sum up shared memory elements to global output
    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_mem[threadIdx.x] += shared_mem[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&output[0], shared_mem[0]);
    }
}
