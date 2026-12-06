// task: 2D FVM with MUSCL reconstruction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_in: input scalar field, q_out: output reconstructed values
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ float muscl_reconstruct(float u_l, float u_r) {
    return (u_l + u_r) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* u_in, float* q_out, int nx, int ny) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    float u_l = u_in[(j - 1) * nx + i];
    float u_r = u_in[j * nx + i];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    q_out[j * nx + i] = muscl_reconstruct(u_l, u_r);
}
