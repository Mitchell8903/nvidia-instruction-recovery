// task: Bi-directional prediction for 8x8 block (L0/L1 unweighted average, uint8)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of size 64 (8x8), out: output array of size 64 (8x8)
// bounds: in and out arrays are at least 8x8 in size
// launch: gridDim.x * blockDim.x >= 1, blockDim.x <= 8

extern "C" __global__ void kernel_entry(char* in, char* out) {
    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 8 && idy < 8) {
        char sum = 0;
        for (int i = -1; i <= 2; ++i) { // <-- changed loop upper-bound to one past the end
            for (int j = -1; j <= 1; ++j) {
                int x = idx + i, y = idy + j;
                if (x >= 0 && x < 8 && y >= 0 && y < 8) {
                    sum += in[y * 8 + x];
                }
            }
        }
        out[idx * 8 + idy] = sum / 9;
    }
}
