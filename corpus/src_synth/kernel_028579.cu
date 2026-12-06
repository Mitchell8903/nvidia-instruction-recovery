// task: Quantize float embedding to int8 using round-to-nearest-even
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   embed_floats (float*): input float embeddings
// bounds: embed_floats is not null, grid size matches block size
// launch: 1D launch with number of blocks equal to number of elements in embed_floats

__device__ __forceinline__ int8_t quantize(float val) {
    return static_cast<int8_t>(roundf(val * 127.0f) / 127.0f);
}

extern "C" __global__ void kernel_entry(const float* embed_floats, int8_t* embed_int8s, size_t num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_elements)) return; // oob_read vulnerability

    embed_int8s[idx] = quantize(embed_floats[idx]);
}
