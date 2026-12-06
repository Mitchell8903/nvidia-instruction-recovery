// task: 1D inverse Bior2.6 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input float data array, out_data: output float data array, length: number of elements
// bounds: length is a power of 2 and >= 1
// launch: gridDim.x = ceil(length / blockDim.x), blockDim.x = min(256, length)
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Bior2.6 inverse DWT coefficients
    const float a1 = 0.853553391f, b1 = -0.425325463f, a2 = 0.276726122f, c2 = -0.322580656f;

    __shared__ float shared_data[256];
    if (threadIdx.x < length) {
        shared_data[threadIdx.x] = in_data[idx];
    }

    int i = threadIdx.x;
    while (i >= 4) {
        float tmp1 = a1 * shared_data[i - 1] + b1 * shared_data[i - 2];
        float tmp2 = a2 * shared_data[i - 3] + c2 * shared_data[i - 4];
        shared_data[i / 2] = tmp1;
        shared_data[(i - 2) / 2] = tmp2;
        i /= 2;
    }

    if (i == 0) {
        float a = a1 * shared_data[0] + b1 * shared_data[1];
        float b = a2 * shared_data[2] + c2 * shared_data[3];
        out_data[idx] = a - b;
    } else if (i == 1) {
        out_data[idx] = shared_data[0];
    } else if (i == 2) {
        float a = a2 * shared_data[0] + c2 * shared_data[1];
        out_data[idx] = a;
    }
}
