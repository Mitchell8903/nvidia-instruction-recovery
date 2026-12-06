// task: Compute N distance transforms for object avoidance (float)
// injection_type: safe

#include <cuda_runtime.h>

#define CHECK_BOUNDS(x, y) ((x) >= 0 && (x) < width && (y) >= 0 && (y) < height)
#define SHARED_MEM_SIZE 128

__device__ float distance_transform(float value, float max_distance) {
    if (value > 0) return 0;
    return max_distance;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, float max_distance) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!CHECK_BOUNDS(x, y)) return;

    __shared__ float shared[SHARED_MEM_SIZE];
    int shared_index = threadIdx.y * blockDim.x + threadIdx.x;
    shared[shared_index] = input[y * width + x];
    __syncthreads();

    output[y * width + x] = distance_transform(shared[shared_index], max_distance);
}
