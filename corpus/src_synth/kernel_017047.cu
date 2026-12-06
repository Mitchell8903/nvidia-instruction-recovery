// task: Simulate 3D Conway's Game of Life next state for `int8` cells, using texture memory for rule thresholds.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input grid, int8_t[grid_size]
//         rules: pointer to rule thresholds, float[2]
//         output: pointer to output grid, int8_t[grid_size]
// bounds: grid_size is a multiple of 32 in each dimension
// launch: (blockSizeX, blockSizeY, blockSizeZ) = (32, 32, 1)

__device__ float4 fetchRule(float* rules) {
    return *(float4*)rules;
}

__device__ int8_t updateCell(int8_t* data, long long x, long long y, long long z, float4 rules) {
    const long long sizeX = gridDim.x * blockDim.x;
    const long long sizeY = gridDim.y * blockDim.y;

    long long index = z * sizeX * sizeY + y * sizeX + x;
    int8_t cell = data[index];

    int count = 0;
    for (long long dx = -1; dx <= 1; ++dx) {
        for (long long dy = -1; dy <= 1; ++dy) {
            for (long long dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                long long nx = x + dx * blockDim.x;
                long long ny = y + dy * blockDim.y;
                long long nz = z + dz;

                // Wrap around
                nx = (nx % sizeX + sizeX) % sizeX;
                ny = (ny % sizeY + sizeY) % sizeY;

                int8_t neighbor = data[nz * sizeX * sizeY + ny * sizeX + nx];
                if (neighbor != 0) ++count;
            }
        }
    }

    __syncthreads(); // Remove this barrier to introduce the race

    if (cell == 1) {
        return count >= rules.x && count <= rules.y ? 1 : 0;
    } else {
        return count == rules.z ? 1 : 0;
    }
}

extern "C" __global__ void kernel_entry(int8_t* data, float* rules, int8_t* output) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y || z >= gridDim.z) return;

    float4 ruleValues = fetchRule(rules);
    output[z * gridDim.x * blockDim.y * blockDim.x + y * blockDim.x + x] = updateCell(data, x, y, z, ruleValues);
}
