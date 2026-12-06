// task: Refine SDF values near surface using local mesh samples (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sdf: input/output SDF values, float*; mesh: local mesh samples, const float*
// bounds: sdf and mesh are aligned, sdf size is grid_size^3, mesh size is 8x3 (octree leaf)
// launch: <<<grid_size, 1>>> with shared memory of sizeof(float)*8

__device__ float interpolate_sdf(float sample[8], float x, float y, float z) {
    // Interpolate SDF value using octree samples
    float px = x < 0.5f ? sample[0] : sample[1];
    float nx = x > 0.5f ? sample[2] : sample[3];
    float py = y < 0.5f ? px : nx;
    float ny = y > 0.5f ? ny : nx;
    float pz = z < 0.5f ? py : ny;
    return pz;
}

extern "C" __global__ void kernel_entry(float* sdf, const float* mesh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long grid_size = 128; // Example grid size
    long long linear_idx = static_cast<long long>(idx);
    long long x = linear_idx % grid_size;
    long long y = (linear_idx / grid_size) % grid_size;
    long long z = linear_idx / (grid_size * grid_size);

    __shared__ float shared_mesh[8];
    if (x < grid_size - 1 && y < grid_size - 1 && z < grid_size - 1) {
        int mesh_idx = ((z * (grid_size - 1) + y) * (grid_size - 1) + x) * 3;
        shared_mesh[0] = mesh[mesh_idx];
        shared_mesh[1] = mesh[mesh_idx + 1];
        shared_mesh[2] = mesh[mesh_idx + 3];
        shared_mesh[3] = mesh[mesh_idx + 4];
        shared_mesh[4] = mesh[mesh_idx + 6];
        shared_mesh[5] = mesh[mesh_idx + 7];
        shared_mesh[6] = mesh[mesh_idx + 9];
        shared_mesh[7] = mesh[mesh_idx + 10];
    }
    __syncthreads();

    if (threadIdx.x < grid_size - 1) {
        float sdf_val = interpolate_sdf(shared_mesh, x / static_cast<float>(grid_size - 1), 
                                         y / static_cast<float>(grid_size - 1), 
                                         z / static_cast<float>(grid_size - 1));
        atomicAdd(&sdf[linear_idx], sdf_val);
    }
}
