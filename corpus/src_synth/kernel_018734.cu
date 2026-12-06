// task: Apply Gaussian blur 3D 3x3x3 on `float` volume using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_volume (input 3D volume), out_volume (output 3D volume), width, height, depth
// bounds: width >= 3, height >= 3, depth >= 3
// launch: grid stride loop with explicit bounds checks and shared memory initialization

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f) / sqrt(2.0f * M_PI);
}

extern "C" __global__ void kernel_entry(const float* in_volume, float* out_volume, int width, int height, int depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < 0 || idx >= width || idy < 0 || idy >= height || idz < 0 || idz >= depth) return;

    __shared__ float shared_volume[3][3][3];

    const int x_offset = -1;
    const int y_offset = -1;
    const int z_offset = -1;

    for (int i = 0; i <= 3; ++i) { // Change < to <=
        for (int j = 0; j <= 3; ++j) { // Change < to <=
            for (int k = 0; k <= 3; ++k) { // Change < to <=
                int x = idx + x_offset + i;
                int y = idy + y_offset + j;
                int z = idz + z_offset + k;

                if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
                    shared_volume[i][j][k] = in_volume[z * width * height + y * width + x];
                } else {
                    shared_volume[i][j][k] = 0.0f;
                }
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                sum += shared_volume[i][j][k] * gaussian(i) * gaussian(j) * gaussian(k);
            }
        }
    }

    out_volume[idz * width * height + idy * width + idx] = sum;
}
