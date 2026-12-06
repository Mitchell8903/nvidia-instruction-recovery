// task: 4D Tensor element-wise multiply (C[n,c,h,w]=A[n,c,h,w]*B[n,c,h,w])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input tensor, B - input tensor, C - output tensor, n - batch size, c - channels, h - height, w - width
// bounds: 0 <= i < n, 0 <= j < c, 0 <= k < h, 0 <= l < w
// launch: grid dim (n/256+1, c, h, w), block dim (256, 1, 1)

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int n, int c, int h, int w) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;
    const long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= n || j >= c || k >= h) return;

    float result = 0.0f;
    for (long long l = 0; l < w; ++l) {
        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
        result += A[(i * c + j) * h * w + k * w + l] * B[(i * c + j) * h * w + k * w + l];
    }

    C[(i * c + j) * h * w + k * w] = result;
}
