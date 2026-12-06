// task: Apply a general 3x3x3 kernel convolution to a 3D grayscale volume (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   volume_data: input 3D volume data, output convolved data
// bounds: volume_data is at least 3x3x3 in size
// launch: grid and block sizes must be multiples of 3
extern "C" __global__ void kernel_entry(float *volume_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    // bounds check
    if (x >= 3 || y >= 3 || z >= 3) return;

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int nx = x + dx;
                const int ny = y + dy;
                const int nz = z + dz;

                // bounds check
                if (nx >= 3 || ny >= 3 || nz >= 3) continue;

                sum += volume_data[(nz * 9) + (ny * 3) + nx];
            }
        }
    }

    volume_data[z * 9 + y * 3 + x] = sum; // OOB write here: z, y, x are out of bounds
}
