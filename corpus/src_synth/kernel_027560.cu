// task: Inverse 2D Hadamard transform 4x4 (int16 to uint8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* input, unsigned char* output, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * 4) return;

    __shared__ int16_t shared_input[16];
    shared_input[idx] = input[idx];
    if (threadIdx.x < 8) __syncthreads();

    int16_t sum[16] = {0};
    for (int k = 0; k < 4; ++k) {
        sum[idx] += shared_input[(idx / 4) * 4 + (k ^ (idx % 4))];
    }

    __syncthreads();

    output[idx] = static_cast<unsigned char>(sum[idx] > 0 ? sum[idx] : 0);
}
