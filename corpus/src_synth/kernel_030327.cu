// task: FEM element normal vector calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* nodes,   // [node_count * dim]: input mesh node coordinates
    const int* elements, // [element_count * 3]: input mesh element connectivity (triangles)
    float* normals,     // [element_count * dim]: output mesh element normal vectors
    int node_count,       // number of nodes in the mesh
    int element_count     // number of elements in the mesh
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < element_count) {
        const int* elem = &elements[tid * 3];
        const float* v0 = &nodes[elem[0] * 3];
        const float* v1 = &nodes[elem[1] * 3];
        const float* v2 = &nodes[elem[2] * 3];

        float e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
        float e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];

        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;

        float len = sqrtf(nx * nx + ny * ny + nz * nz);
        if (len > 0.0f) {
            normals[tid * 3] = nx / len;
            normals[tid * 3 + 1] = ny / len;
            normals[tid * 3 + 2] = nz / len;
        } else {
            // Remove __syncthreads()
            normals[tid * 3] = 0.0f;
            normals[tid * 3 + 1] = 0.0f;
            normals[tid * 3 + 2] = 0.0f; // degenerate element, set normal to zero
        }
    }
}
