// task: Update a 3D grid with potential energy contributions from a source (float, Gaussian blur)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   potential_energy [out]: 3D grid of potential energy
//        source_position [in]: position of the source
//        sigma [in]: standard deviation for Gaussian blur
// bounds: potential_energy is a 3D grid with dimensions (nx, ny, nz)
// launch: 1D block size, e.g., dim3(8, 8, 1), grid size calculated based on nx, ny, and nz

extern "C" __global__ void kernel_entry(float* potential_energy, float* source_position, float sigma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z;

    int nx = gridDim.x * blockDim.x;
    int ny = gridDim.y * blockDim.y;
    int nz = gridDim.z * blockDim.z;

    if (i < nx && j < ny && k < nz) {
        float dx = i - source_position[0];
        float dy = j - source_position[1];
        float dz = k - source_position[2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared > 0.0f) {
            float gaussian_value = __expf(-distance_squared / (2.0f * sigma * sigma));
            atomicAdd(&potential_energy[i * ny * nz + j * nz + k], gaussian_value);
        }
    }
}
