// task: Deposit SPH particle properties onto a mesh (float, SPH interpolation).
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle positions and densities, float4 (x,y,z,density)
// bounds: particles count is known and passed as gridDim.x * blockDim.x
// launch: 1D block, gridDim.x * blockDim.x threads

__device__ float linear_interpolate(float x, float x0, float y0, float x1, float y1) {
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(const float4* particles, float* mesh, int* indices, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float px = particles[idx].x;
    const float py = particles[idx].y;
    const float pz = particles[idx].z;
    const float density = particles[idx].w;

    const int mesh_dim = 1024; // Example mesh dimension
    const float step = 1.0f / (mesh_dim - 1);

    for (int i = 0; i < mesh_dim; ++i) {
        for (int j = 0; j < mesh_dim; ++j) {
            for (int k = 0; k < mesh_dim; ++k) {
                const float mx = i * step;
                const float my = j * step;
                const float mz = k * step;

                const float dx = px - mx;
                const float dy = py - my;
                const float dz = pz - mz;

                const float dist_squared = dx * dx + dy * dy + dz * dz;

                if (dist_squared <= h * h) {
                    const float w = linear_interpolate(dist_squared, 0.0f, 1.0f, h * h, 0.0f);
                    mesh[i * mesh_dim * mesh_dim + j * mesh_dim + k] += density * w;
                }
            }
        }
    }
}
