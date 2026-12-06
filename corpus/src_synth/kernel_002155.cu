// task: Scale 3D float2 IFFT output by N*M*K factor
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of complex floats (N*M*K), out: output array of scaled complex floats (N*M*K)
// bounds: N, M, K are positive integers
// launch: gridDim.x = ceil(N/1024), blockDim.x = 1024; gridDim.y = ceil(M/1024), blockDim.y = 1024; gridDim.z = K
extern "C" __global__ void kernel_entry(float* in, float* out, int N, int M, int K) {
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (k >= K) return;

    __shared__ float s_in[1024];
    s_in[threadIdx.x] = in[k*N*M + blockIdx.y*blockDim.y + threadIdx.y + blockIdx.x*gridDim.x*1024];
    // Removed __syncthreads()

    int idx = k*N*M + blockIdx.y*blockDim.y + threadIdx.y + blockIdx.x*gridDim.x*1024;
    out[idx] = s_in[threadIdx.x] * (N * M * K);
}
