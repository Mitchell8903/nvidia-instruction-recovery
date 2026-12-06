// task: Compose two transformations (R,t * R',t', float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - (4x4 matrix, char[64]), B - (4x4 matrix, char[64])
// bounds: None
// launch: Grid-Stride Loop, no shared memory

extern "C" __global__ void kernel_entry(char* A, char* B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 16) return; // 4x4 matrix has 16 elements

    float a[4], b[4];
    for (int i = 0; i < 4; ++i) {
        a[i] = static_cast<float>(reinterpret_cast<char*>(A)[idx * 4 + i]);
        b[i] = static_cast<float>(reinterpret_cast<char*>(B)[idx * 4 + i]);
    }

    float result = 0.0f;
    for (int j = 0; j < 4; ++j) {
        result += a[j] * b[j];
    }

    reinterpret_cast<char*>(A)[idx * 4 + 1] = static_cast<char>(result); // Out-of-bounds write
}
