// task: CEM calculate field curl on uniform grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* field - input vector field, size (nx * ny * nz * 3)
//         float* curl - output curl field, size (nx * ny * nz * 3)
// bounds: nx > 0, ny > 0, nz > 0
// launch: gridDim.x = (nx + blockDim.x - 1) / blockDim.x,
//         gridDim.y = (ny + blockDim.y - 1) / blockDim.y,
//         gridDim.z = (nz + blockDim.z - 1) / blockDim.z
//         blockDim.x, blockDim.y, blockDim.z should fit within the block dimensions limit

extern "C" __global__ void kernel_entry(float* field, float* curl, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        const int i = idx * 3;
        const int j = idy * nx * 3;
        const int k = idz * nx * ny * 3;

        float curl_x = field[(i + 1) % nx + j + k] - field[i % nx + j + k];
        float curl_y = field[i + (j + 1) % ny + k] - field[i + j % ny + k];
        float curl_z = field[i + j + (k + 1) % nz] - field[i + j + k % nz];

        // Correct for boundary conditions
        if (nx > 1) {
            curl_x += field[(i - 1 + nx) % nx + j + k];
        }
        if (ny > 1) {
            curl_y += field[i + (j - 1 + ny) % ny + k];
        }
        if (nz > 1) {
            curl_z += field[i + j + (k - 1 + nz) % nz];
        }

        curl_x *= 0.5f / nx;
        curl_y *= 0.5f / ny;
        curl_z *= 0.5f / nz;

        // Removed __syncthreads() here to introduce the race condition
        curl[i] = curl_x;          // Race occurs here with concurrent writes and reads
        curl[i + 1] = curl_y;
        curl[i + 2] = curl_z;
    }
}
