// task: Compute the frustum of a camera in world coordinates for culling (float3, camera parameters in constant memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cameraParams: pointer to float4 containing (near, far, aspect, fov)
// bounds: cameraParams is valid for the entire grid size
// launch: 1 block with 32 threads

__device__ void calculateFrustumPlanes(float *planes, const float4 *cameraParams) {
    float near = cameraParams->x;
    float far = cameraParams->y;
    float aspect = cameraParams->z;
    float fov = cameraParams->w;

    float halfWidth = near * tan(fov / 2.0f);
    float halfHeight = halfWidth / aspect;

    planes[0] = 1.0f; // Normal of plane (right)
    planes[1] = -halfWidth;
    planes[2] = 0.0f;
    planes[3] = 0.0f;

    planes[4] = 1.0f; // Normal of plane (left)
    planes[5] = halfWidth;
    planes[6] = 0.0f;
    planes[7] = 0.0f;

    planes[8] = 1.0f; // Normal of plane (top)
    planes[9] = 0.0f;
    planes[10] = halfHeight;
    planes[11] = 0.0f;

    planes[12] = 1.0f; // Normal of plane (bottom)
    planes[13] = 0.0f;
    planes[14] = -halfHeight;
    planes[15] = 0.0f;

    planes[16] = 1.0f; // Normal of plane (near)
    planes[17] = 0.0f;
    planes[18] = 0.0f;
    planes[19] = near;

    planes[20] = 1.0f; // Normal of plane (far)
    planes[21] = 0.0f;
    planes[22] = 0.0f;
    planes[23] = -far;
}

extern "C" __global__ void kernel_entry(float *planes, const float4 *cameraParams) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx == 0) {
        calculateFrustumPlanes(planes, cameraParams);
    }
}
