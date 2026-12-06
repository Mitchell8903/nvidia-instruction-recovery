// task: Warp-level sum reduction for cost aggregation (float, 7x7 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data array
// bounds: input_data is at least size 49 * (gridDim.x * blockDim.x)
// launch: gridDim.x * blockDim.x must be a power of 2, blockDim.x <= 32

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data) {
    const int window_size = 7;
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long start_idx = global_idx * window_size * window_size;

    if (start_idx >= gridDim.x * blockDim.x * window_size * window_size) {
        return;
    }

    float sum = 0.0f;
    for (int row = 0; row < window_size; ++row) {
        for (int col = 0; col < window_size; ++col) {
            const long long idx = start_idx + row * window_size + col;
            if (idx >= gridDim.x * blockDim.x * window_size * window_size) {
                break;
            }
            sum += input_data[idx];
        }
    }

    __shared__ float shared_sum[32];
    int tid = threadIdx.x;
    int warp_id = tid / warpSize;
    shared_sum[tid] = warp_reduce(sum);

    // Introduce barrier divergence
    if (tid < 16) {
        __syncthreads();
    }
    __syncthreads();

    if (tid == 0) {
        output_data[blockIdx.x * blockDim.x / warpSize] = shared_sum[16];
    }
}
