// task: Adjust brightness (C[i]=A[i]+B) for half image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[input image], B[brightness adjustment], C[output image]
// bounds: A and C must be at least width*height in size, B is a single value
// launch: grid stride loop with 1D block

__device__ float clamp(float x, float minVal, float maxVal) {
    return (x < minVal) ? minVal : ((x > maxVal) ? maxVal : x);
}

extern "C" __global__ void kernel_entry(const float* A, const float B, float* C, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height / 2) { // Change to include an out-of-bounds write
        C[idx] = clamp(A[idx] + B, 0.0f, 1.0f);
    }
}
