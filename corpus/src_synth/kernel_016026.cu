// task: Compute variance of temperature in a 3D volume using shared memory for block-level variance (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input 3D temperature array, float*
// bounds: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = depth
// launch: dynamic, varying block sizes and grid sizes
extern "C" __global__ void kernel_entry(float* data, float* output) {
    const int width = 1024;
    const int height = 1024;
    const int depth = 1024;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    __shared__ float shared_data[32][32];
    float local_sum = 0.0f;
    float local_count = 0.0f;

    if (x < width && y < height && z < depth) {
        int idx = z * width * height + y * width + x;
        local_sum += data[idx];
        local_count += 1.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && x + s < width) {
            int idx = z * width * height + y * width + (x + s);
            local_sum += data[idx]; // Out-of-bounds read here
            local_count += 1.0f;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_data[threadIdx.y][threadIdx.x] = local_sum / local_count;
    }

    __syncthreads();

    float block_sum = 0.0f;

    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        block_sum += shared_data[j][threadIdx.x];
    }

    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.y == 0) {
        output[blockIdx.z] = block_sum / (blockDim.y * 32);
    }
}
