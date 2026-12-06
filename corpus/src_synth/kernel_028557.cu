// task: Dequantize int8 embedding to float symmetric per-tensor (x = y * scale)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y - input int8 embeddings, scale - per-tensor scaling factor, n - number of elements
// bounds: 0 <= i < n for all accesses
// launch: (n+255)/256, 1, 1

extern "C" __global__ void kernel_entry(int8_t* y, float* scale, float* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = static_cast<float>(y[i]) * scale[0];
    }
}
