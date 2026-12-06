// task: Generate normal map from 3D point cloud (float points, 3x3 neighbor plane fit)
// injection_type: raw_data_race

// args:   inPoints[3*N]: input 3D point cloud, N points, each with x,y,z coordinates
// bounds: N > 0, no duplicate points
// launch: grid stride loop, block size (Bx, By) * (Tx, Ty) such that Bx*Tx >= 3 and By*Ty >= 3

#include <cuda_runtime.h>

__device__ float normalAtPoint(float* inPoints, int idx, int N) {
    long long x = idx / 3;
    if (x < 0 || x >= N) return -1.0f;

    float x1 = inPoints[3 * ((x + 0 + (N - 1)) % N)];
    float y1 = inPoints[3 * ((x + 0 + (N - 1)) % N) + 1];
    float z1 = inPoints[3 * ((x + 0 + (N - 1)) % N) + 2];

    float x2 = inPoints[3 * ((x + 0 + (N + 1)) % N)];
    float y2 = inPoints[3 * ((x + 0 + (N + 1)) % N) + 1];
    float z2 = inPoints[3 * ((x + 0 + (N + 1)) % N) + 2];

    float x3 = inPoints[3 * ((x + 1 + (N - 1)) % N)];
    float y3 = inPoints[3 * ((x + 1 + (N - 1)) % N) + 1];
    float z3 = inPoints[3 * ((x + 1 + (N - 1)) % N) + 2];

    float v1x = x2 - x1;
    float v1y = y2 - y1;
    float v1z = z2 - z1;

    float v2x = x3 - x1;
    float v2y = y3 - y1;
    float v2z = z3 - z1;

    float normal_x = v1y * v2z - v1z * v2y;
    float normal_y = v1z * v2x - v1x * v2z;
    float normal_z = v1x * v2y - v1y * v2x;

    float norm = sqrtf(normal_x * normal_x + normal_y * normal_y + normal_z * normal_z);
    if (norm == 0.0f) return -1.0f;

    return normal_x / norm;
}

extern "C" __global__ void kernel_entry(float* inPoints, float* outNormals, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __syncthreads(); // Move sync before write
    outNormals[3 * idx] = normalAtPoint(inPoints, idx, N);
    outNormals[3 * idx + 1] = normalAtPoint(inPoints, idx, N);
    outNormals[3 * idx + 2] = normalAtPoint(inPoints, idx, N);
}
