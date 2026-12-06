// task: Float 1D Inverse Haar Wavelet Transform (IDWT)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of size 2^n, out: output array of size 2^n
// bounds: n >= 0
// launch: gridDim.x = blockDim.x * 2^k; blockDim.x = power of 2; k >= 0
extern "C" __global__ void kernel_entry(float* in, float* out) {
    int N = gridDim.x * blockDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    __shared__ float s_in[512];
    s_in[threadIdx.x] = (idx < N) ? in[idx] : 0.0f;
    // Removed the sync here to introduce the race

    // Grid-stride loop for IDWT
    int stride = blockDim.x;
    while (stride > 1) {
        int half_stride = stride / 2;
        if (threadIdx.x < half_stride) {
            s_in[threadIdx.x] = s_in[threadIdx.x] + 0.5f * s_in[threadIdx.x + half_stride];
            s_in[threadIdx.x + half_stride] = s_in[threadIdx.x] - 0.5f * s_in[threadIdx.x + half_stride];
        }
        __syncthreads();
        stride /= 2;
    }

    // Write result to output array
    if (idx < N) {
        out[idx] = s_in[threadIdx.x];
    }
}
