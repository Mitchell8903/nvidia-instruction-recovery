// task: Element-wise power (x^y) for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fastpow(float x, int y) {
    if (y == 0) return 1.0f;
    else if (y == 1) return x;
    else if (y < 0) return fastpow(1.0f / x, -y);
    else if ((y & 1) == 0) {
        float temp = fastpow(x, y / 2);
        return temp * temp;
    } else {
        float temp = fastpow(x, (y - 1) / 2);
        return temp * temp * x;
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input_x, const int* input_y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = input_x[idx];  // WAW race here
    }
}
