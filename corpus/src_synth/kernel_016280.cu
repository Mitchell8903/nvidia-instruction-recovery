// task: Propagate agent influence to adjacent grid cells (float, shared memory)
// injection_type: oob_write

// args:   float *influenceGrid, int width, int height, int depth
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: grid-stride loop, block size (16, 16, 1)

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float *influenceGrid, int width, int height, int depth) {
    const long long idx = (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.y * blockDim.x +
                          (blockIdx.x * blockDim.x + threadIdx.x);

    if (idx >= width * height * depth) return;

    float currentValue = influenceGrid[idx];

    // Bounds-checking
    if (currentValue != 0.0f) {
        int x = idx % width;
        int y = (idx / width) % height;
        int z = idx / (width * height);

        __shared__ float s_influence[16][16];

        // Load neighboring cells into shared memory
        if (x < width - 1 && y < height - 1 && z < depth - 1) {
            s_influence[threadIdx.y][threadIdx.x] = influenceGrid[(z + 1) * width * height + (y + 1) * width + (x + 1)];
        }

        __syncthreads();

        if (x > 0 && y > 0 && z > 0) {
            float neighborValue = s_influence[threadIdx.y - 1][threadIdx.x - 1];
            influenceGrid[idx] += clamp(neighborValue, -1.0f, 1.0f);
        }
    }

    // Inject out-of-bounds write
    if (idx == width * height * depth - 1) {
        influenceGrid[idx + 1] = 0.0f; // Out-of-bounds write
    }

    __syncthreads();
}
