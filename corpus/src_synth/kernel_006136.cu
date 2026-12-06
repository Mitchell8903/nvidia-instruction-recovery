// task: Batched F_p^2 field arithmetic (addition, multiplication) using warp intrinsics.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input tensor of size [batch_size, height, width], B - input tensor of size [batch_size, height, width], C - output tensor of size [batch_size, height, width]
// bounds: batch_size > 0, height > 0, width > 0
// launch: grid stride loop over (height, width) dimensions

__device__ __forceinline__ int modulo_p2(int x, int p) {
    return (x + p - 1) % p;
}

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    float* C,
    int batch_size,
    int height,
    int width
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int b_idx = blockIdx.z;
    const int base_offset = b_idx * height * width;

    __shared__ float shared_A[16];
    __shared__ float shared_B[16];

    int A_offset = base_offset + idy * width + idx;
    int B_offset = A_offset;

    if (idx < 16 && idy < 16) {
        shared_A[threadIdx.y * 16 + threadIdx.x] = A[A_offset];
        shared_B[threadIdx.y * 16 + threadIdx.x] = B[B_offset];
    }

    __syncthreads();

    int C_offset = A_offset;

    if (idx < width && idy < height) {
        float a = shared_A[threadIdx.y * 16 + threadIdx.x];
        float b = shared_B[threadIdx.y * 16 + threadIdx.x];

        // F_p^2 addition
        float add_result = fmod(a + b, 2.0f);

        // F_p^2 multiplication
        float mul_result = fmod(a * b, 2.0f);

        C[C_offset] = add_result;
    }
}
