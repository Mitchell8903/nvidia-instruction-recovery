// task: Compute a 2D histogram of ray hit distances (int, atomic add, 2D grid)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(int binWidth, int numBinsX, int numBinsY, const int* distances, int** bins) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long rayIndex = 3LL * idx; // Assuming distances are stored as [rayIndex, distanceX, distanceY]
    int distanceX = distances[rayIndex + 1];
    int distanceY = distances[rayIndex + 2];

    int binX = clamp(distanceX / binWidth, 0, numBinsX - 1);
    int binY = clamp(distanceY / binWidth, 0, numBinsY - 1);

    atomicAdd(&bins[binY][binX], 1);
    __syncthreads(); // Ensure all reads are completed

    if (idx == 0) {
        bins[binY][binX + 1] = 0; // Out-of-bounds read
    }
}
