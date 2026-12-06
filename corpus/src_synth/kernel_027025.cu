// task: Fuse HVS mask calculation and `float` watermark embedding in DCT domain.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* hvs_mask,
    const float* input,
    float* output,
    int width,
    int height,
    int pitch
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char shared_hvs_mask[32 * 32];
    __shared__ float shared_input[32 * 32];

    long long global_idx = y * pitch + x;
    shared_input[threadIdx.y * 32 + threadIdx.x] = input[global_idx];
    shared_hvs_mask[threadIdx.y * 32 + threadIdx.x] = hvs_mask[global_idx];

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }

    if (shared_hvs_mask[threadIdx.y * 32 + threadIdx.x] > 0) {
        float value = shared_input[threadIdx.y * 32 + threadIdx.x];
        float watermark = 0.5f;
        output[global_idx] = value * watermark;
    } else {
        output[global_idx] = shared_input[threadIdx.y * 32 + threadIdx.x];
    }
}
