// task: Disparity map scaling (int16 to float, D_out = D_in * scale)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* D_in, float* D_out, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __syncthreads();
    int16_t disparity = D_in[idx];
    float scaled_disparity = static_cast<float>(disparity) * scale;
    D_out[idx] = scaled_disparity;
}
