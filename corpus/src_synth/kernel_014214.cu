// task: 2D inverse Db2 DWT column-wise on half data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in[0]: input array, out[1]: output array
// bounds: width <= blockDim.x * gridDim.x, height <= blockDim.y * gridDim.y
// launch: 2D launch, grid-stride loop

__device__ float db2_low(float x) {
    return (x + 1.0f) * 0.5f;
}

__device__ float db2_high(float x) {
    return (x - 1.0f) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int bid = blockIdx.y * blockDim.x + blockIdx.x;
    const long long global_id = (long long)tid + bid * (long long)width;

    if (global_id >= (long long)height * width) return;

    float* in_col = &in[global_id];
    float* out_col = &out[global_id];

    __shared__ float s_data[256];

    int idx = tid;
    while (idx < height / 4) {
        s_data[idx] = db2_low(in_col[idx]);
        s_data[idx + height / 4] = db2_high(in_col[idx + height / 4]);

        if (idx < height / 4) {
            float low = db2_low(s_data[idx]);
            float high = db2_high(s_data[idx + height / 4]);
            s_data[idx] = low;
            s_data[idx + height / 4] = high;
        }

        __syncthreads(); // Removed synchronization barrier

        idx += blockDim.y * gridDim.y;
    }

    if (tid < height / 4) {
        out_col[tid] = s_data[tid];
        out_col[tid + height / 4] = s_data[tid + height / 4];
    }
}
