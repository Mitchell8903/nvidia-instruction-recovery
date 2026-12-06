// task: Store compressed lightmap data (float, RLE or block compression)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input lightmap data, out: output compressed data, size: number of elements in data
// bounds: data is at least size elements long
// launch: grid-stride loop, block size 128

__device__ float clamp(float value) {
    return fmin(fmax(value, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(const float* data, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    float value = data[idx];
    value = clamp(value);

    out[idx + 1] = value; // Out-of-bounds write
}
