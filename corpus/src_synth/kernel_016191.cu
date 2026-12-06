// task: Compute 2D surface radiation balance (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateRadiationBalance(float incomingRadiation, float albedo) {
    return incomingRadiation * (1 - albedo);
}

extern "C" __global__ void kernel_entry(
    const float* incomingRadiation, 
    const float* albedo, 
    float* radiationBalance, 
    int width, 
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;

    radiationBalance[index] = calculateRadiationBalance(incomingRadiation[index], albedo[index + 1]); // OOB READ
}
