// task: 3D inverse Haar DWT processing float volume with shared memory tiling for planes
// injection_type: safe

#include <cuda_runtime.h>

#define TILE_SIZE 16

__device__ float2 dwt(float a, float b) {
    return make_float2(0.5f * (a + b), 0.5f * (b - a));
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height, 
    int depth
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    __shared__ float shared[TILE_SIZE][TILE_SIZE];

    if (x < width && y < height && z < depth) {
        int idx = z * width * height + y * width + x;
        shared[threadIdx.y][threadIdx.x] = input[idx];
    }

    __syncthreads();

    for (int s = TILE_SIZE / 2; s > 0; s /= 2) {
        if (threadIdx.x < s && threadIdx.y < s) {
            float2 tmp = dwt(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y + s][threadIdx.x]);
            shared[threadIdx.y][threadIdx.x] = tmp.x;
            shared[threadIdx.y + s][threadIdx.x] = tmp.y;
        }
        __syncthreads();
    }

    if (x < width && y < height && z < depth) {
        int idx = z * width * height + y * width + x;
        output[idx] = shared[threadIdx.y][threadIdx.x];
    }
}
