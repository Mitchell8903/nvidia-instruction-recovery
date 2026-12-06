// task: Pheromone matrix read using __cache_L1_CG hint (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float load_with_cache_hint(float* ptr) {
    return *ptr; // Cache line size is typically 32 bytes, so this will use __cache_L1_CG if appropriate
}

extern "C" __global__ void kernel_entry(float* pheromone_matrix, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        __syncthreads(); // Missing barrier here
        float value = load_with_cache_hint(&pheromone_matrix[idx]);
        output[idx] = value;
    }
}
