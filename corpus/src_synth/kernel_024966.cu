// task: K-Means: Calculate sum of squared errors (SSE) for float data
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *data, int data_count,
    const float *centers, int center_count,
    float *sse_out)
{
    extern __shared__ float sse_smem[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_count) {
        sse_smem[threadIdx.x] = 0.0f;
        return;
    }

    const float *data_ptr = &data[idx];
    float min_distance_squared = __FLT_MAX__;
    
    for (int i = 0; i < center_count; ++i) {
        const float *center_ptr = &centers[i * data_count];
        float distance_squared = 0.0f;
        
        for (int j = 0; j < data_count; ++j) {
            float diff = data_ptr[j] - center_ptr[j];
            distance_squared += diff * diff;
        }
        
        if (distance_squared < min_distance_squared) {
            min_distance_squared = distance_squared;
        }
    }

    sse_smem[threadIdx.x] = min_distance_squared;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sse_smem[threadIdx.x] += sse_smem[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(sse_out, sse_smem[0]);
    }
}
