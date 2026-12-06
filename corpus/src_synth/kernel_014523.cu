// task: 1D inverse DWT for multi-channel audio data (float, Haar)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[input data], N[signal length], M[number of channels], stride[stride between channels]
// bounds: N is a power of two; 1 <= M <= 32; stride >= M * sizeof(float)
// launch: grid-stride loop, one thread per channel element

__device__ float haar_inverse_transform(float x0, float x1) {
    return 0.5f * (x0 + x1);
}

extern "C" __global__ void kernel_entry(float* x, int N, int M, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    long long channel_idx = idx / N;
    long long local_idx = idx % N;

    __shared__ float shared_data[256];
    int smem_idx = threadIdx.x;
    shared_data[smem_idx] = x[idx];
    __syncthreads();

    for (int s = 1; s < N; s <<= 1) {
        if (local_idx >= s) break;
        long long partner_idx = local_idx ^ s;
        float transformed = haar_inverse_transform(shared_data[smem_idx], shared_data[partner_idx]);
        // Remove the if condition to allow multiple threads to write to the same address
        shared_data[smem_idx] = transformed;  // WAW race injection
        __syncthreads();
    }

    x[idx] = shared_data[smem_idx];
}
