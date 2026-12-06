// task: Midpoint Rule for double semicircle top half (sqrt(1-x^2)) with cooperative groups reduction with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float midpoint_rule(float x) {
    return sqrtf(1 - x * x);
}

extern "C" __global__ void kernel_entry(const char* args, const short* bounds, const int* launch,
                                       float* result) {
    const long long N = *(long long*)args;
    const int blockDimX = gridDim.x * blockDim.y * blockDim.z;
    const int threadIdxX = (blockIdx.x * blockDim.y + blockIdx.y) * blockDim.z + threadIdx.z;

    __shared__ float s_sum[32];

    if (threadIdxX < N / blockDimX) {
        long long index = (long long)threadIdxX * blockDimX + threadIdxX;
        float x = (float)index / ((float)N - 1.0f);
        s_sum[threadIdx.x] = midpoint_rule(x); // Removed __syncthreads()
    } else {
        s_sum[threadIdx.x] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_sum[0]);
    }
}
