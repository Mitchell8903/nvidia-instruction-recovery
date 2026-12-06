// task: Apply flux correction at AMR grid interfaces (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   flux_in: input fluxes, flux_out: output corrected fluxes, grid_mask: AMR grid mask, nx: number of cells in x direction, ny: number of cells in y direction, nz: number of cells in z direction
// bounds: grid_mask is 1 for active cells, 0 otherwise; all dimensions are at least 2 to avoid boundary issues
// launch: gridDim.x = (nx + 31) / 32, blockDim.x = 32; gridDim.y = (ny + 31) / 32, blockDim.y = 32; gridDim.z = (nz + 31) / 32, blockDim.z = 32

extern "C" __global__ void kernel_entry(float* flux_in, float* flux_out, int* grid_mask, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= nx || y >= ny || z >= nz) return;

    long long idx = ((long long)z * ny + y) * nx + x;

    if (grid_mask[idx] == 1) {
        float flux_x = flux_in[idx - 1];
        float flux_y = flux_in[idx - ny];
        float flux_z = flux_in[idx - nx * ny];

        // Perform flux correction
        float corrected_flux = flux_x + flux_y + flux_z;

        // Remove the synchronization barrier to introduce WAR data race
        // __syncthreads();

        flux_out[idx] = corrected_flux;
    } else {
        flux_out[idx] = flux_in[idx];
    }
}
