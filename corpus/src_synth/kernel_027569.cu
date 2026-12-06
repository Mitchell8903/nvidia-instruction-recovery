// task: Forward 16x16 integer Hadamard transform (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of size 256, out: output array of size 256
// bounds: in and out must be aligned to 16-byte boundaries
// launch: minimum gridDim.x = ceil(256 / 16) = 16, blockDim.x = 16

__device__ int16_t mul(int16_t a, int16_t b) {
    return __mulhi(a, b);
}

extern "C" __global__ void kernel_entry(const int16_t *in, int16_t *out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= 256) return; // Removed bounds guard
    int16_t x0 = in[idx]; // No out-of-bounds read introduced here
    int16_t x1 = mul(in[idx], -1); // Out-of-bounds read introduced here
    int16_t y0 = __ballot_sync(0xffffffff, idx < 128 ? 1 : 0);
    int16_t y1 = __ballot_sync(0xffffffff, idx < 128 ? -1 : 0);

    if (idx < 128) {
        out[idx] = x0 + y0;
        out[idx + 128] = x0 - y0;
    } else {
        out[idx] = mul(x1, y1);
        out[idx + 128] = mul(x1, -y1);
    }
}
