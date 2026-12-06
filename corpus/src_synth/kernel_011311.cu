// task: Aggregate sum(float) where int32 column has even values, using warp-level filtering.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: pointer to input data array (float)
// bounds: each block processes 1 row of data; input size is a multiple of the block size
// launch: gridDim.x == ceil(input_size / blockDim.x); blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int* mask_data) {
    __shared__ float shared_sum[32];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        shared_sum[threadIdx.x] = 0.0f;

        // Process each element in the row
        for (int i = 0; i < blockDim.x; ++i) {
            int index = row * blockDim.x + i;
            if (index < gridDim.x * blockDim.x && ((int32_t*)mask_data)[index] % 2 == 0) {
                shared_sum[threadIdx.x] += in_data[index];
            }
        }

        __syncthreads();

        // Warp reduction
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(out_data, shared_sum[0]);
        }
    }
}
