// task: TV regularization, float, using `__ballot_sync` for identifying active voxels
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float safe_div(float a, float b) {
    return (b != 0.0f) ? a / b : 0.0f;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const char* mask,
    float* output,
    int width,
    int height,
    int depth
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long idx = static_cast<long long>(z) * width * height + y * width + x;
    float value = input[idx];
    char is_active = mask[idx];

    __shared__ int active_voxels[256];
    int shared_idx = threadIdx.x % 256;

    if (is_active > 0) {
        active_voxels[shared_idx] = 1;
    } else {
        active_voxels[shared_idx] = 0;
    }

    __syncthreads();

    int count = __ballot_sync(0xFFFFFFFF, active_voxels[threadIdx.x % 256]) & 0x3FF;

    if (count > 1) {
        float sum = value * count;
        output[idx + 1] = safe_div(sum, static_cast<float>(count)); // Out-of-bounds write
    } else {
        output[idx] = value;
    }
}
