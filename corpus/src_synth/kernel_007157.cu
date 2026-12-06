// task: Calculate individual bond angles and store them (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculateAngle(float3 p1, float3 p2, float3 p3) {
    float3 v1 = make_float3(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z);
    float3 v2 = make_float3(p3.x - p2.x, p3.y - p2.y, p3.z - p2.z);

    float dotProduct = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    float lengthV1 = sqrtf(v1.x * v1.x + v1.y * v1.y + v1.z * v1.z);
    float lengthV2 = sqrtf(v2.x * v2.x + v2.y * v2.y + v2.z * v2.z);

    if (lengthV1 == 0.0f || lengthV2 == 0.0f) {
        return 0.0f; // Avoid division by zero
    }

    float cosAngle = dotProduct / (lengthV1 * lengthV2);
    cosAngle = fmaxf(fminf(cosAngle, 1.0f), -1.0f); // Clamp to valid range

    return acosf(cosAngle) * 180.0f / M_PI; // Convert radians to degrees
}

extern "C" __global__ void kernel_entry(float* positions, float* angles, int numAtoms) {
    int atomIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (atomIndex >= numAtoms - 2) {
        return;
    }

    float3 p1 = make_float3(positions[atomIndex * 3], positions[atomIndex * 3 + 1], positions[atomIndex * 3 + 2]);
    float3 p2 = make_float3(positions[(atomIndex + 1) * 3], positions[(atomIndex + 1) * 3 + 1], positions[(atomIndex + 1) * 3 + 2]);
    float3 p3 = make_float3(positions[(atomIndex + 2) * 3], positions[(atomIndex + 2) * 3 + 1], positions[(atomIndex + 2) * 3 + 2]);

    angles[atomIndex] = calculateAngle(p1, p2, p3);
    // WAW data race introduced here: multiple threads can write to the same angle slot
}
