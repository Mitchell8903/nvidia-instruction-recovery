// task: 1D inverse Db2 DWT with texture memory for input (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data(float*): input and output array, N(int): size of the array
// bounds: N must be a power of two
// launch: gridDim.x = ceil(N / 256), blockDim.x = 256

__device__ float db2_filter(float x) {
    const float filter[] = {0.2924f, 0.8365f};
    return filter[0] * x + filter[1];
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    __shared__ float shared_data[512];

    // Load data into shared memory
    int i = idx;
    while (i < N / 2) {
        shared_data[threadIdx.x] = db2_filter(data[i]);
        if (threadIdx.x == 0) {
            shared_data[511 - threadIdx.x] = db2_filter(data[N / 2 + i]);
        }
        data[i] = shared_data[threadIdx.x];
        data[N / 2 + i] = shared_data[511 - threadIdx.x];
        __syncthreads();
        i += blockDim.x;
    }

    // In-place DWT computation
    for (int s = blockDim.x; s < N / 2; s <<= 1) {
        int j = idx * s;
        while (j + s < N / 2) {
            float a = data[j];
            float b = data[j + s];
            data[j] = a + b;
            data[j + s] = a - b;
            j += blockDim.x << 1;
        }
    }

    __syncthreads();
}
