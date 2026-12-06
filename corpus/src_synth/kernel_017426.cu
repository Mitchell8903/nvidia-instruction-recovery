// task: Compute normals for N triangle meshes (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_THREADS 256

extern "C" __global__ void kernel_entry(float* vertices, float* normals, int* indices, int numVertices, int numTriangles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    __shared__ float v0[3], v1[3], v2[3];

    for (int i = tid; i < numTriangles; i += stride) {
        const int index = i * 3;
        const int v0Index = indices[index];
        const int v1Index = indices[index + 1];
        const int v2Index = indices[index + 2];

        if (v0Index >= numVertices || v1Index >= numVertices || v2Index >= numVertices) {
            continue; // Bounds check
        }

        v0[0] = vertices[v0Index * 3];
        v0[1] = vertices[v0Index * 3 + 1];
        v0[2] = vertices[v0Index * 3 + 2];

        v1[0] = vertices[v1Index * 3];
        v1[1] = vertices[v1Index * 3 + 1];
        v1[2] = vertices[v1Index * 3 + 2];

        v2[0] = vertices[v2Index * 3];
        v2[1] = vertices[v2Index * 3 + 1];
        v2[2] = vertices[v2Index * 3 + 2];

        __syncthreads();

        float normal[3];
        normal[0] = (v1[1] - v0[1]) * (v2[2] - v0[2]) - (v1[2] - v0[2]) * (v2[1] - v0[1]);
        normal[1] = (v1[2] - v0[2]) * (v2[0] - v0[0]) - (v1[0] - v0[0]) * (v2[2] - v0[2]);
        normal[2] = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);

        // Normalize the normal
        float length = sqrtf(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        if (length > 0.0f) {
            normal[0] /= length;
            normal[1] /= length;
            normal[2] /= length;
        } else {
            normal[0] = 0.0f;
            normal[1] = 0.0f;
            normal[2] = 0.0f;
        }

        __syncthreads();

        const int nIndex = index * 3 + 1; // Shifted by +1
        normals[nIndex + 0] = normal[0];   // Out-of-bounds write
        normals[nIndex + 1] = normal[1];
        normals[nIndex + 2] = normal[2];

        __syncthreads();
    }
}
