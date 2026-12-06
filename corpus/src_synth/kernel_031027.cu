// task: Forward modeling acoustic 3D (time domain), single precision, using shared memory for stencil
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input data, output: Output data, size: Size of the grid
// bounds: All indices must be within the range [0, size-1]
// launch: Grid size and block size are arbitrary, but block size should be a power of two for optimal performance

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float shared_mem[32][32];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < size && y < size) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int idx_x = x + i;
                int idx_y = y + j;

                if (idx_x >= 0 && idx_x < size && idx_y >= 0 && idx_y < size) {
                    shared_mem[threadIdx.y][threadIdx.x] += input[idx_y * size + idx_x];
                }
            }
        }

        // Removed __syncthreads()

        output[y * size + x] = shared_mem[threadIdx.y][threadIdx.x];
    }
}
