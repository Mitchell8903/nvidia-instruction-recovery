// task: Volume ray casting for average intensity projection (AIP) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *volume_data - volume data array
// bounds: volume_data is a 3D array with dimensions width, height, depth
// launch: grid-stride loop over volume pixels, block size (16, 16, 1)
extern "C" __global__ void kernel_entry(float *volume_data, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float intensity = 0.0f;
    for (int z = 0; z < depth; ++z) {
        const int idx = y * width * depth + x * depth + z;
        intensity += volume_data[idx];
    }
    intensity /= depth;

    // Store the average intensity in a shared memory or output buffer
    extern __shared__ float s_intensity[];
    s_intensity[threadIdx.y * blockDim.x + threadIdx.x] = intensity;
    __syncthreads();

    // Reduce to one value per block and store it in global memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_intensity[threadIdx.y * blockDim.x + threadIdx.x] += s_intensity[(threadIdx.y * blockDim.x + threadIdx.x) + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int block_x = blockIdx.x;
        const int block_y = blockIdx.y;
        const int block_idx = block_y * gridDim.x + block_x;
        // Store the result in a global memory buffer or use atomic operations
        extern __shared__ float s_result[];
        s_result[block_idx] = s_intensity[0];
    }
}
