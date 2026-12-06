// task: Interpolate flow variables to particle positions using trilinear interpolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   flow_data - 4D float array of shape (nz, ny, nx, 3) containing velocity vectors
// bounds: grid size (nx, ny, nz) is known and fixed at compile time
// launch: kernel should be launched with a grid stride loop over particles

extern "C" __global__ void kernel_entry(float* flow_data, float* particle_positions, float* interpolated_flow, int nx, int ny, int nz) {
    // Get particle index
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (particle_idx >= gridDim.x * blockDim.x) return; // Handle out-of-bounds particles

    // Unpack particle position
    float px = particle_positions[particle_idx * 3];
    float py = particle_positions[particle_idx * 3 + 1];
    float pz = particle_positions[particle_idx * 3 + 2];

    // Calculate integer indices and fractional parts for interpolation
    int ix = __float2int_rd(px);
    int iy = __float2int_rd(py);
    int iz = __float2int_rd(pz);

    float fx = px - ix;
    float fy = py - iy;
    float fz = pz - iz;

    // Bounds checking for indices
    ix = max(0, min(nx - 1, ix));
    iy = max(0, min(ny - 1, iy));
    iz = max(0, min(nz - 1, iz));

    // Fetch surrounding points and their weights
    float w000 = (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    float w100 = fx * (1.0f - fy) * (1.0f - fz);
    float w010 = (1.0f - fx) * fy * (1.0f - fz);
    float w110 = fx * fy * (1.0f - fz);
    float w001 = (1.0f - fx) * (1.0f - fy) * fz;
    float w101 = fx * (1.0f - fy) * fz;
    float w011 = (1.0f - fx) * fy * fz;
    float w111 = fx * fy * fz;

    // Interpolate
    interpolated_flow[particle_idx * 3] =
        flow_data[(iz * ny + iy) * nx + ix] * w000 +
        flow_data[(iz * ny + iy) * nx + ix + 1] * w100 +
        flow_data[(iz * ny + iy + 1) * nx + ix] * w010 +
        flow_data[(iz * ny + iy + 1) * nx + ix + 1] * w110 +
        flow_data[((iz + 1) * ny + iy) * nx + ix] * w001 +
        flow_data[((iz + 1) * ny + iy) * nx + ix + 1] * w101 +
        flow_data[((iz + 1) * ny + iy + 1) * nx + ix] * w011 +
        flow_data[((iz + 1) * ny + iy + 1) * nx + ix + 1] * w111;
    // Out-of-bounds write
    interpolated_flow[particle_idx * 3 + 1] = 0.0f; // Intentionally out of bounds to cause an error
}
