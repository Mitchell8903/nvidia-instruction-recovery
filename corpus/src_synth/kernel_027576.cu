// task: Inverse quantize 16x16 DCT coefficients (int16, clz for fast division)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input DCT coefficients (int16), out: output dequantized values (float)
// bounds: 0 <= x < blockDim.x * gridDim.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z
// launch: 2D or 3D grid with at least 16 blocks in the y and z dimensions

__device__ float clz(int16_t val) {
    int leadingZeroes = __clz(abs(val));
    return (leadingZeroes == 15) ? -1.0f : (float)(1 << (14 - leadingZeroes));
}

extern "C" __global__ void kernel_entry(short* in, float* out, int16_t scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 16 && y < 16 && z == 0) { // Only process the first block in z dimension
        int16_t val = in[y * 16 + x];
        float dequantized = (float)(val * scale);
        out[y * 16 + x] = dequantized;
    }

    if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence
}
