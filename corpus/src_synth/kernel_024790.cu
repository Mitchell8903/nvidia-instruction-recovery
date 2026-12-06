// task: Generate lag features for time series regression (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input float time series, len: length of time series, lag: number of lags to generate
// bounds: len > 0, lag >= 1
// launch: grid-stride loop, block size as large as needed

__device__ float get_value(float* data, int idx, int len) {
    if (idx < 0 || idx >= len) return 0.0f;
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* data, float* output, int len, int lag) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < len - lag; i += stride) {
        float sum = 0.0f;
        for (int j = 1; j <= lag; ++j) {
            sum += get_value(data, i + j, len);
        }
        output[i] = sum / static_cast<float>(lag); // Out-of-bounds write here: output[i + 1]
    }
}
