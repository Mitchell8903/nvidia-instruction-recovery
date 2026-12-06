// task: Convert `int16` to `float` audio samples (C[i] = A[i] / 32768.0f)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __inline__ float convert_int16_to_float(int16_t val) {
    return static_cast<float>(val) / 32768.0f;
}

extern "C" __global__ void kernel_entry(const int16_t* A, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = convert_int16_to_float(A[i]);
        C[i] = convert_int16_to_float(A[i]);  // Injected write-after-write
    }
}
