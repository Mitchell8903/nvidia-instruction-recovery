// task: BEM 3D surface mesh normal vector calculation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nverts - number of vertices in the mesh
//         nfaces - number of faces in the mesh
//         verts  - float pointer to vertex coordinates, layout is [x0, y0, z0, x1, y1, z1, ..., xn-1, yn-1, zn-1]
//         faces  - int pointer to face indices, layout is [v00, v01, v02, v10, v11, v12, ..., vn-1, vn0, vn1, vn2]
//         norms  - float pointer to output normal vectors, layout is [nx0, ny0, nz0, nx1, ny1, nz1, ..., nxn-1, nyn-1, nzn-1]
// bounds: nverts > 0, nfaces > 0, verts and faces point to valid memory
// launch: <<<nverts / 256 + 1, 256>>>
extern "C" __global__ void kernel_entry(int nverts, int nfaces, const float* verts, const int* faces, float* norms) {
    long long vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid < nverts) {
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        for (int i = 0; i < nfaces; ++i) {
            int fstart = i * 3;
            int v1 = faces[fstart];
            int v2 = faces[fstart + 1];
            int v3 = faces[fstart + 2];
            if (vid == v1 || vid == v2 || vid == v3) {
                float x1 = verts[v1 * 3];
                float y1 = verts[v1 * 3 + 1];
                float z1 = verts[v1 * 3 + 2];
                float x2 = verts[v2 * 3];
                float y2 = verts[v2 * 3 + 1];
                float z2 = verts[v2 * 3 + 2];
                float x3 = verts[v3 * 3];
                float y3 = verts[v3 * 3 + 1];
                float z3 = verts[v3 * 3 + 2];

                if (vid == v1) {
                    norms[vid * 3] += (y2 - y3) * (z3 - z2); // WAW race here
                    norms[vid * 3 + 1] += (z2 - z3) * (x3 - x2);
                    norms[vid * 3 + 2] += (x2 - x3) * (y3 - y2);
                } else if (vid == v2) {
                    norms[vid * 3] += (y3 - y1) * (z1 - z3); // WAW race here
                    norms[vid * 3 + 1] += (z3 - z1) * (x1 - x3);
                    norms[vid * 3 + 2] += (x3 - x1) * (y1 - y3);
                } else if (vid == v3) {
                    norms[vid * 3] += (y1 - y2) * (z2 - z1); // WAW race here
                    norms[vid * 3 + 1] += (z1 - z2) * (x2 - x1);
                    norms[vid * 3 + 2] += (x1 - x2) * (y2 - y1);
                }
            }
        }
    }
}
