// task: Simulate `float` snow cover fraction evolution using a temperature index model.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *cover, const float *temp, int width, int height, float alpha
// bounds: 0 <= x < width, 0 <= y < height, temp values in Celsius
// launch: grid-stride loop over all pixels

__device__ float distance(float t1, float t2) {
    return fabs(t1 - t2);
}

extern "C" __global__ void kernel_entry(float *cover, const float *temp, int width, int height, float alpha) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_temp[32];

    int tid = threadIdx.x;
    s_temp[tid] = temp[y * width + x];
    // Removed the sync, causing a race
    // __syncthreads();

    float avg_temp = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        avg_temp += s_temp[i];
    }
    avg_temp /= blockDim.x;

    if (distance(s_temp[tid], avg_temp) > alpha) {
        cover[y * width + x] = 1.0f;
    } else {
        cover[y * width + x] = 0.0f;
    }
}
