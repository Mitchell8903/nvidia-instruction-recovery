// task: Quantize and dequantize weights for int8 GEMV (float32 -> int8 -> float32).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   W: input weights in float32, N: number of rows, M: number of columns, scale: quantization scale, zero_point: quantization zero point, output: output buffer in float32
// bounds: N > 0, M > 0, scale != 0.0f, zero_point is within the valid range for int8
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

__device__ __forceinline__ int8_t quantize(float val, float scale, int8_t zero_point) {
    return static_cast<int8_t>(round(val / scale + zero_point));
}

__device__ __forceinline__ float dequantize(int8_t qval, float scale, int8_t zero_point) {
    return (qval - zero_point) * scale;
}

extern "C" __global__ void kernel_entry(const float* W, int N, int M, float scale, int8_t zero_point, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    for (int j = 0; j < M; ++j) {
        const float val = W[idx * M + j];
        const int8_t qval = quantize(val, scale, zero_point);
        const float deqval = dequantize(qval, scale, zero_point);

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            output[idx] += deqval;
        }
    }
}
