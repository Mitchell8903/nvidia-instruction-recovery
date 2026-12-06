// task: Compute face normal vectors for general polyhedral cells (double, cross product of edge vectors)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_coords - double* to vertex coordinates, f_indices - int* to face indices, n_faces - int number of faces, n_vertices - int number of vertices
// bounds: n_faces * 3 <= length of f_indices, n_vertices * 3 <= length of d_coords
// launch: at least (n_faces / blockDim.x + 1) blocks

extern "C" __global__ void kernel_entry(double* d_coords, int* f_indices, double* normals, int n_faces, int n_vertices) {
    const int face_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_idx >= n_faces) return;

    const int v0_idx = f_indices[face_idx * 3];
    const int v1_idx = f_indices[face_idx * 3 + 1];
    const int v2_idx = f_indices[face_idx * 3 + 2];

    const double x0 = d_coords[v0_idx * 3];
    const double y0 = d_coords[v0_idx * 3 + 1];
    const double z0 = d_coords[v0_idx * 3 + 2];

    const double x1 = d_coords[v1_idx * 3];
    const double y1 = d_coords[v1_idx * 3 + 1];
    const double z1 = d_coords[v1_idx * 3 + 2];

    const double x2 = d_coords[v2_idx * 3];
    const double y2 = d_coords[v2_idx * 3 + 1];
    const double z2 = d_coords[v2_idx * 3 + 2];

    // Removed __syncthreads()

    const double nx = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0);
    const double ny = (z1 - z0) * (x2 - x0) - (x1 - x0) * (z2 - z0);
    const double nz = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);

    const double norm = sqrt(nx * nx + ny * ny + nz * nz);

    normals[face_idx * 3] = nx / norm;
    normals[face_idx * 3 + 1] = ny / norm;
    normals[face_idx * 3 + 2] = nz / norm;
}
