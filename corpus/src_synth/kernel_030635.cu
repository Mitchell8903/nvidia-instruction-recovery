// task: FDTD 3D update with frequency-dependent absorption (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* field, float* absorption, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return;
    }

    float* fieldPtr = &field[z * width * height + y * width + x];
    float* absorptionPtr = &absorption[z * width * height + y * width + x];

    // Perform FDTD update with frequency-dependent absorption
    __syncthreads();
    float updatedValue = (*fieldPtr) - (*absorptionPtr) * (*fieldPtr);
    *fieldPtr = updatedValue;
}
