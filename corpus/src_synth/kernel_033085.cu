// task: Compute scrypt's block mixing function `ROTM(X, Y)` for 128-bit blocks
// injection_type: safe

// args:   X (input buffer), Y (output buffer)
// bounds: X and Y must be at least 32 bytes in size
// launch: grid stride loop; each block handles up to 64 bytes

#include <cuda_runtime.h>

__device__ __forceinline__ void rotl(char *x, char *y) {
    for (int i = 0; i < 16; ++i) {
        y[i] = x[(i + 3) & 15];
    }
}

extern "C" __global__ void kernel_entry(char *X, char *Y, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        for (int i = 0; i < 32; ++i) {
            Y[idx * 32 + i] = X[idx * 32 + i];
        }
        for (int j = 1; j < 16; ++j) {
            rotl(&Y[(idx * 32)], &X[(idx * 32)]);
        }
    }
}
