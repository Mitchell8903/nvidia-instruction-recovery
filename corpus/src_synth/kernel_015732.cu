// task: Compute `float` sea ice deformation rate.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float computeDeformationRate(float strainX, float strainY, float strainXY) {
    return sqrt(strainX * strainX + 2 * strainXY * strainXY + strainY * strainY);
}

extern "C" __global__ void kernel_entry(float* deformationRates, const float* strainsX, const float* strainsY, const float* strainsXY, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        deformationRates[y * width + x] = computeDeformationRate(strainsX[y * width + x], strainsY[y * width + x], strainsXY[y * width + x]);
        __syncthreads(); // Missing synchronization barrier
    }
}
