// task: CEM mesh vertex coordinate transformation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vertices - input vertex coordinates, nverts - number of vertices, transform - 4x4 transformation matrix
// bounds: nverts > 0, transform is a valid 4x4 matrix in row-major order
// launch: grid-stride loop over vertices

__device__ float3 matmul(float3 v, const float* m) {
    return make_float3(
        v.x * m[0] + v.y * m[1] + v.z * m[2] + m[3],
        v.x * m[4] + v.y * m[5] + v.z * m[6] + m[7],
        v.x * m[8] + v.y * m[9] + v.z * m[10] + m[11]
    );
}

extern "C" __global__ void kernel_entry(float* vertices, int nverts, const float* transform) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nverts) return;

    float3 v = make_float3(vertices[idx * 3], vertices[idx * 3 + 1], vertices[idx * 3 + 2]);
    float3 transformed = matmul(v, transform);

    // Removed __syncthreads() to introduce WAR data race
    vertices[idx * 3] = transformed.x;
    vertices[idx * 3 + 1] = transformed.y;
    vertices[idx * 3 + 2] = transformed.z;
}
