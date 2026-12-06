// task: Ray Tracing 3D calculation of received sound pressure level (SPL) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rays_ptr: input, float*, rays in 4D space (x,y,z,d)
// bounds: rays_ptr points to a valid array of size >= block_size * grid_size
// launch: (block_size, block_size, block_size), (grid_size, grid_size, grid_size)
extern "C" __global__ void kernel_entry(float* rays_ptr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= blockDim.x || idy >= blockDim.y || idz >= blockDim.z) {
        return;
    }

    // Calculate ray position and direction
    float x = rays_ptr[idx * 4];
    float y = rays_ptr[idy * 4 + 1];
    float z = rays_ptr[idz * 4 + 2];
    float d = rays_ptr[idz * 4 + 3];

    // Perform ray tracing calculation (simplified example)
    float received_spl = d * x * y * z; // Placeholder for actual SPL calculation

    // Store result
    rays_ptr[idx * 4] = received_spl;
}
