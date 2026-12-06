// task: Calculate volume of a tetrahedral mesh (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vertices: pointer to array of float[3] representing vertex coordinates
// bounds: vertices is at least 4 * 3 elements long, grid and block sizes are powers of 2
// launch: 1 block per tetrahedron, each block processes one tetrahedron

__device__ float calc_volume(float* v0, float* v1, float* v2, float* v3) {
    return fabsf(v0[0]*(v1[1]*v2[2] + v1[2]*v3[1] - v1[2]*v2[1] - v1[1]*v3[2]) +
                 v0[1]*(v1[2]*v2[0] + v1[0]*v3[2] - v1[2]*v3[0] - v1[0]*v2[2]) +
                 v0[2]*(v1[0]*v2[1] + v1[1]*v3[0] - v1[0]*v3[1] - v1[1]*v2[0])) / 6.0f;
}

extern "C" __global__ void kernel_entry(float* vertices, float* volumes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) return; // Only process tetrahedrons

    long long tet_idx = ((long long)blockIdx.y << 2) + idx - 4;
    float v0[3], v1[3], v2[3], v3[3];
    
    v0[0] = vertices[tet_idx * 3];   v0[1] = vertices[tet_idx * 3 + 1];   v0[2] = vertices[tet_idx * 3 + 2];
    v1[0] = vertices[(tet_idx + 1) * 3]; v1[1] = vertices[(tet_idx + 1) * 3 + 1]; v1[2] = vertices[(tet_idx + 1) * 3 + 2];
    v2[0] = vertices[(tet_idx + 2) * 3]; v2[1] = vertices[(tet_idx + 2) * 3 + 1]; v2[2] = vertices[(tet_idx + 2) * 3 + 2];
    v3[0] = vertices[(tet_idx + 3) * 3]; v3[1] = vertices[(tet_idx + 3) * 3 + 1]; v3[2] = vertices[(tet_idx + 3) * 3 + 2];

    volumes[idx - 4] = calc_volume(v0, v1, v2, v3);
}
