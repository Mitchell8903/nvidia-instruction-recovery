// task: Store nearest 2D site ID and distance for a grid cell using float Euclidean distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: float, y: float - coordinates of the point to find nearest neighbors for.
// bounds: grid width is 1024, grid height is 1024.
// launch: threads per block (16, 16), blocks per grid ((1024+15)/16, (1024+15)/16)
extern "C" __global__ void kernel_entry(float x, float y) {
    const int cellWidth = 16;
    const int cellHeight = 16;

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= 1024 || j >= 1024) return;

    float minDist = __FLT_MAX__;
    int nearestId = -1;

    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            long long ni = i + di;
            long long nj = j + dj;

            if (ni >= 0 && ni < 1024 && nj >= 0 && nj < 1024) {
                float dist = sqrtf((x - ni) * (x - ni) + (y - nj) * (y - nj));
                if (dist < minDist) {
                    minDist = dist;
                    nearestId = ni + nj * 1024;
                }
            }
        }
    }

    // Store result in global memory
    extern __shared__ float sharedMemory[];
    int offset = threadIdx.x + threadIdx.y * blockDim.x;
    if (offset < 32) {
        sharedMemory[offset] = minDist;
        sharedMemory[1024 + offset] = nearestId;
    }
    __syncthreads();

    // Reduce to one thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (offset < s) {
            float dist = sharedMemory[offset * 2];
            int id = sharedMemory[1024 + offset * 2];
            if (dist < minDist) {
                minDist = dist;
                nearestId = id;
            }
        }
    }

    // Write result
    extern __shared__ float globalMemory[];
    globalMemory[threadIdx.x] = minDist;
    globalMemory[1024 + threadIdx.x] = nearestId;
}
