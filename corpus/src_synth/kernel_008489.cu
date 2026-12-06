// task: Per-pixel alpha blending (C=A*alpha+B*(1-alpha)) `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float char_to_float(char c) {
    return static_cast<float>(c - 128);
}

__device__ char float_to_char(float f) {
    return static_cast<char>(f + 128);
}

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, float alpha) {
    const int width = gridDim.x * blockDim.x;
    const int height = blockDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idxA = y * static_cast<long long>(width) + x;
        const long long idxB = idxA;
        const long long idxC = idxA;

        float a_float = char_to_float(A[idxA]);
        float b_float = char_to_float(B[idxB]);

        if (threadIdx.x % 2 == 0) {
            __syncthreads(); // Introduces barrier divergence
        }

        float result = a_float * alpha + b_float * (1.0f - alpha);

        C[idxC] = float_to_char(result);
    }
}
