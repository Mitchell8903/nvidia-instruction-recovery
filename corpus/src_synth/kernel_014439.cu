// task: 1D lifting scheme DWT predict step (Db2.2, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in - input array of floats, out - output array of floats, stride - stride between elements, n - number of elements
// bounds: in and out arrays have at least 2 * n elements
// launch: grid size should be (n + blockDim.x - 1) / blockDim.x, block size should be any multiple of 32

__device__ float predict(float a0, float a1, float a2) {
    return 0.5f * (a0 - a2);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int stride, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int i = idx * stride;
        float p = predict(in[i - 2], in[i - 1], in[i]);
        out[i] = p;
    }
}
