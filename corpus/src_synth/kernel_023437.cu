// task: Monte Carlo Integration for float 3D sphere volume (f(x,y,z)=1 inside sphere) with cooperative groups reduction using Halton sequences
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float halton(int i, int base) {
    float result = 0.0f;
    for (int j = 0; i > 0; ++j) {
        result += ((i % base) / static_cast<float>(base)) * (1.0f / static_cast<float>(base));
        i /= base;
    }
    return result;
}

__device__ float point_in_sphere() {
    int dim = 3;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    float u = halton(index, 2);
    float v = halton(index, 3);
    float w = halton(index, 5);

    float x = (u - 0.5f) * 2.0f;
    float y = (v - 0.5f) * 2.0f;
    float z = (w - 0.5f) * 2.0f;

    return sqrt(x * x + y * y + z * z) <= 1.0f ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(int num_points, float* result) {
    __shared__ float shared_result[256];
    int idx = threadIdx.x;
    float local_result = 0.0f;

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < static_cast<long long>(num_points); i += gridDim.x * blockDim.x) {
        local_result += point_in_sphere();
    }

    shared_result[idx] = local_result;
    // Injecting barrier divergence
    if (idx < 128) { __syncthreads(); }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (idx < s) {
            shared_result[idx] += shared_result[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        atomicAdd(result, shared_result[0]);
    }
}
