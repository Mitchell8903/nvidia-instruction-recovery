// task: Apply a median filter to a property field (float, 3x3x3 stencil, shared memory sort)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define STENCIL_SIZE 3

__device__ void sort(float* data, int count) {
    for (int stride = count / 2; stride > 0; stride /= 2) {
        for (int i = 0; i < count - stride; ++i) {
            if (data[i] > data[i + stride]) {
                float temp = data[i];
                data[i] = data[i + stride];
                data[i + stride] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= size || idy >= size || idz >= size) return;

    __shared__ float stencil[STENCIL_SIZE * STENCIL_SIZE * STENCIL_SIZE];

    int s_idx = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int x = idx + dx;
                int y = idy + dy;
                int z = idz + dz;

                if (x >= 0 && x < size && y >= 0 && y < size && z >= 0 && z < size) {
                    stencil[s_idx++] = in_data[z * size * size + y * size + x];
                } else {
                    stencil[s_idx++] = -INFINITY; // Use a small value or handle as needed
                }
            }
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    sort(stencil, STENCIL_SIZE * STENCIL_SIZE * STENCIL_SIZE);

    int median_index = s_idx / 2;
    out_data[idz * size * size + idy * size + idx] = stencil[median_index];
}
