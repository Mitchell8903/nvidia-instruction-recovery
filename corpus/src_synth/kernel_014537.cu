// task: 3D inverse Haar DWT with periodic padding and shared memory (float, Z-slice)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output 3D float array, size (nx * ny * nz)
// bounds: nx >= 2, ny >= 2, nz = 1
// launch: gridDim.x * blockDim.x == ceil(nx / 2), gridDim.y * blockDim.y == ceil(ny / 2), gridDim.z == 1

extern "C" __global__ void kernel_entry(float* data, int nx, int ny) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx / 2 && idy < ny / 2) {
        float a1 = data[(idx * 2) * ny * 1 + (idy * 2) * 1 + 0];
        float b1 = data[(idx * 2) * ny * 1 + (idy * 2) * 1 + 1];
        float c1 = data[(idx * 2) * ny * 1 + (idy * 2 + 1) * 1 + 0];
        float d1 = data[(idx * 2) * ny * 1 + (idy * 2 + 1) * 1 + 1];

        float a2 = (a1 + b1 + c1 + d1) / 4.0f;
        float b2 = (a1 - b1 + c1 - d1) / 4.0f;
        float c2 = (a1 + b1 - c1 - d1) / 4.0f;
        float d2 = (a1 - b1 - c1 + d1) / 4.0f;

        data[(idx * 2) * ny * 1 + (idy * 2) * 1 + 2] = a2; // Out-of-bounds write
        data[(idx * 2) * ny * 1 + (idy * 2) * 1 + 3] = b2;
        data[(idx * 2) * ny * 1 + (idy * 2 + 1) * 1 + 2] = c2;
        data[(idx * 2) * ny * 1 + (idy * 2 + 1) * 1 + 3] = d2;
    }
}
