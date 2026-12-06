// task: 1D inverse Haar DWT on float data with streaming stores
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input float array; out_data: output float array; N: size of the input array
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x = N / 2

__device__ void stream_write(float* __restrict__ out, int index, float value) {
    out[index] = value;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    const int i = idx * 2;
    const float a = in_data[i];
    const float b = in_data[i + 1];

    float c = (a + b) * 0.5f; // Average
    float d = (b - a) * 0.5f; // Difference

    stream_write(out_data, idx, c); // Removed the if condition to introduce WAW race
}
