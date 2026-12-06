// task: Transform N 3D points by N rotation matrices using texture memory for matrices (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define N 1024 // Example value for demonstration

extern "C" __global__ void kernel_entry(float* points, float* rotations, float* output, int numPoints) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numPoints)) return;

    __shared__ float s_rot[9];
    if (threadIdx.x < 3) {
        for (int i = 0; i < 3; ++i) {
            s_rot[threadIdx.x * 3 + i] = rotations[idx * 9 + threadIdx.x * 3 + i];
        }
    }

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Remove __syncthreads() here to introduce the WAR race
    float resultX = s_rot[0] * x + s_rot[1] * y + s_rot[2] * z;
    float resultY = s_rot[3] * x + s_rot[4] * y + s_rot[5] * z;
    float resultZ = s_rot[6] * x + s_rot[7] * y + s_rot[8] * z;

    output[idx * 3] = resultX;
    output[idx * 3 + 1] = resultY;
    output[idx * 3 + 2] = resultZ;
}
