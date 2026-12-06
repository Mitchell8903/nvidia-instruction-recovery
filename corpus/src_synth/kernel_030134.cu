// task: Convert triangle list to a mesh data structure with vertex normals (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   tris[3*N]: input triangle vertices as flat array, N triangles
//         norms[N*9]: output per-vertex normals as flat array
// bounds: 0 <= i < N for valid indices
// launch: grid stride loop over triangles

__device__ void normalize(float& x, float& y, float& z) {
    float len = sqrtf(x*x + y*y + z*z);
    if (len != 0.0f) {
        x /= len;
        y /= len;
        z /= len;
    }
}

extern "C" __global__ void kernel_entry(float* tris, float* norms, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        int i0 = 3 * tid;
        int i1 = i0 + 1;
        int i2 = i0 + 2;

        float v0x = tris[i0];
        float v0y = tris[i0+1];
        float v0z = tris[i0+2];

        float v1x = tris[i1]; // unchanged
        float v1y = tris[i1+1]; // unchanged
        float v1z = tris[i1+2]; // unchanged

        float v2x = tris[i2 + 1]; // shifted by +1
        float v2y = tris[i2 + 2]; // shifted by +1
        float v2z = tris[i2 + 3]; // shifted by +1

        float ex = v1x - v0x;
        float ey = v1y - v0y;
        float ez = v1z - v0z;

        float fx = v2x - v0x;
        float fy = v2y - v0y;
        float fz = v2z - v0z;

        float nx = ey * fz - ez * fy;
        float ny = ez * ex - ex * fz;
        float nz = ex * fy - ey * fx;

        normalize(nx, ny, nz);

        norms[9*tid + 0] = nx;
        norms[9*tid + 1] = ny;
        norms[9*tid + 2] = nz;

        norms[9*tid + 3] = nx;
        norms[9*tid + 4] = ny;
        norms[9*tid + 5] = nz;

        norms[9*tid + 6] = nx;
        norms[9*tid + 7] = ny;
        norms[9*tid + 8] = nz;
    }
}
