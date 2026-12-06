// task: 2D inverse Haar DWT for block-wise input-output (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input data in shared memory; out: output data in global memory
// bounds: in[0:size*size] is valid, size is power of 2
// launch: (1, 1, 1), blocks per grid determined by size

__device__ float inverse_haar_transform(float x, float y) {
    return (x + y) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size * size) return;

    float x = in[idx];
    float y = 0.0f;

    for (int s = size >> 1; s > 0; s >>= 1) {
        const int j = idx / s;
        const int k = idx % s;
        if (k & 1) {
            x -= y;
        }
        y = inverse_haar_transform(x, in[j * size + k ^ s]);
    }

    out[idx + 1] = y; // OUT-OF-BOUNDS WRITE
}
