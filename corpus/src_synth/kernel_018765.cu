// task: 3D volume histogram using `atomicAdd` and `shared` memory per block before global reduction
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int clamp(int value, int min_value, int max_value) {
    return value < min_value ? min_value : (value > max_value ? max_value : value);
}

extern "C" __global__ void kernel_entry(const char* d_data, int width, int height, int depth, int* h_histogram) {
    extern __shared__ int s_histogram[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    int value = static_cast<int>(d_data[idz * width * height + idy * width + idx]);
    s_histogram[threadIdx.x] = 0;
    // Removed __syncthreads() to introduce a race condition
    if (value >= 0 && value < width * height * depth) {
        atomicAdd(&s_histogram[value], 1);
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_histogram[threadIdx.x] += s_histogram[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&h_histogram[idz * width * height + idy * width], s_histogram[0]);
    }
}
