// task: Ray Tracing 3D ray-mesh intersection using a BVH (Bounding Volume Hierarchy) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rays_d: device pointer to rays direction, rays_o: device pointer to rays origin, mesh_v: device pointer to mesh vertices, mesh_f: device pointer to mesh faces, num_rays: number of rays, num_faces: number of faces in the mesh
// bounds: num_rays and num_faces are non-negative
// launch: gridDim.x = (num_rays + blockDim.x - 1) / blockDim.x; blockIdx.x * blockDim.x + threadIdx.x < num_rays

extern "C" __global__ void kernel_entry(const float* rays_d, const float* rays_o, const float* mesh_v, const int* mesh_f, int num_rays, int num_faces) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (ray_idx >= num_rays) return;

    // BVH traversal and intersection logic here
    atomicAdd((int*)0, 1); // Remove the atomic operation to introduce a WAW race
}
