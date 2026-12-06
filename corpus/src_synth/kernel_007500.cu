// task: Sort particles by Morton code using `double` precision positions and ulong keys
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* pos - particle positions (x, y, z)
//        ulong* key - particle keys
// bounds: grid size is at most 1024x1024
// launch: 1D block size is at least 32 and multiple of 32

extern "C" __global__ void kernel_entry(double* pos, ulong* key) {
    // Calculate global index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        double x = pos[idx * 3];  // Out-of-bounds read here
        double y = pos[idx * 3 + 1];
        double z = pos[idx * 3 + 2];

        // Calculate Morton code
        ulong mortonCode = 0;
        mortonCode |= (ulong)((int)x & 0xFF) << 0;
        mortonCode |= (ulong)((int)y & 0xFF) << 8;
        mortonCode |= (ulong)((int)z & 0xFF) << 16;

        key[idx] = mortonCode;
    }
}
