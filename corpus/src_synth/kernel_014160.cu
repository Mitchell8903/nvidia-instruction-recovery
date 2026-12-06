// task: 1D forward Haar DWT with warp-level processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float h(float x) {
    return 0.5f * (1.0f + x);
}

__device__ float g(float x) {
    return 0.5f * (1.0f - x);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N
) {
    extern __shared__ float s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        s_data[threadIdx.x] = input[idx];
        __syncthreads();

        for (int s = 1; s <= blockDim.x; s <<= 1) {
            int j = idx - s;
            if (j >= 0 && (j & s) == 0) {
                float hi = h(s_data[threadIdx.x]);
                float lo = g(s_data[j + s]); // OOB READ HERE
                s_data[threadIdx.x] = hi;
                s_data[j + s] = lo;
            }
            __syncthreads();
        }

        output[idx] = s_data[0];
    }
}
