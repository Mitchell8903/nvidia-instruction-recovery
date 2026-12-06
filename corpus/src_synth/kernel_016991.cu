// task: Simulate 3D Conway's Game of Life next state for `int8` cells, implementing a layered shared memory approach for 3D neighborhoods.
// injection_type: oob_write

// args:   gridDimX: x dimension of the grid
// bounds: gridDimX * blockDim.x <= 2^31
// launch: block size should be power of 2, e.g., (8, 8, 8)

#include <cuda_runtime.h>

__device__ int32_t getNeighborhoodSum(int8_t* __restrict__ data, int x, int y, int z, int width, int height, int depth) {
    const int offsets[27] = {
        -1, -1, -1, -1, 0, -1, 1, -1, -1, -1, 1, 0, -1, 1, 1, -1, -1, 0, -1, 1, 0, 1, -1, 1, 0, 1, 1
    };
    int32_t sum = 0;
    for (int i = 0; i < 27; ++i) {
        int nx = x + offsets[i * 3] + width * ((x + offsets[i * 3]) >= width);
        int ny = y + offsets[i * 3 + 1] + height * ((y + offsets[i * 3 + 1]) >= height);
        int nz = z + offsets[i * 3 + 2] + depth * ((z + offsets[i * 3 + 2]) >= depth);
        sum += (int)data[nx + ny * width + nz * width * height];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ input, int8_t* __restrict__ output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ int8_t sharedData[32][32][32];
    int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    long long idx = x + y * width + z * width * height;
    sharedData[tz][ty][tx] = input[idx];
    __syncthreads();

    if (x < width && y < height && z < depth) {
        int32_t sum = getNeighborhoodSum(input, x, y, z, width, height, depth);
        if (sharedData[tz][ty][tx] == 1) {
            output[idx + 1] = sum == 2 || sum == 3;  // Shifted write index by +1
        } else {
            output[idx] = sum == 3;
        }
    }
}
