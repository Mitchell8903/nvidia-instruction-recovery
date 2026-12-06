// task: Cooperative group search `int` array for first element greater than block average
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define BLOCK_SIZE 256

__device__ int compute_block_average(int* data, int tid) {
    float sum = 0;
    const int block_size = blockDim.x;
    const int num_elements = gridDim.x * blockDim.x;

    for (int i = tid; i < num_elements; i += block_size * gridDim.x) {
        sum += static_cast<float>(data[i]);
    }

    return __float2int_rn(sum / num_elements);
}

extern "C" __global__ void kernel_entry(int* data, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Compute block average
    int avg = compute_block_average(data + bid * blockDim.x, tid);

    // Find first element greater than block average
    for (int i = tid; i < blockDim.x; ++i) {
        if (data[bid * blockDim.x + i] > avg) {
            result[bid] = data[bid * blockDim.x + i];
            break;
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    // Reduce to find the first element greater than block average across blocks
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            int other = bid * blockDim.x + tid + s;
            if (other < gridDim.x * blockDim.x && data[other] > avg) {
                result[bid] = data[other];
            }
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) {
        result[bid] = __shfl_sync(0xFFFFFFFF, result[bid], 0);
    }
}
