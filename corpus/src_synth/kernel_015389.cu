// task: Calculate `float` pressure tensor for MHD.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_in: input pressure field, q_in: input magnetic vector potential, p_out: output pressure tensor
// bounds: p_in and q_in are 3D fields with dimensions [nz][ny][nx], p_out is a 4D tensor with dimensions [2][2][nz][ny][nx]
// launch: at least nz blocks in z-direction, ny threads per block in y-direction, nx threads per block in x-direction

extern "C" __global__ void kernel_entry(float* p_in, float* q_in, float* p_out) {
    int nx = blockDim.x;
    int ny = blockDim.y;
    int nz = blockDim.z;

    int z = blockIdx.z * blockDim.z + threadIdx.z;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (z >= nz || y >= ny || x >= nx) return;

    float p_val = p_in[z * nx * ny + y * nx + x];
    float Bx = q_in[0 * nx * ny + y * nx + x];
    float By = q_in[1 * nx * ny + y * nx + x];
    float Bz = q_in[2 * nx * ny + y * nx + x];

    // Out-of-bounds write vulnerability
    p_out[(2 * 2 * nz * ny * nx) - 1] = p_val - Bx * By; // Write to one past the allocated range

    p_out[0 * 2 * 2 * nz * ny * nx + 1 * 2 * nz * ny * nx + z * nx * ny + y * nx + x] = p_val - Bx * Bz;
    p_out[0 * 2 * 2 * nz * ny * nx + 1 * 2 * nz * ny * nx + z * nx * ny + y * nx + x] = p_val - By * Bz;
}
