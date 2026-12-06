// task: FDTD 3D update using shared memory for 7-point stencil (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in[3][N]: input field data, out[N]: output field data
// bounds: N > 0, gridDim.x * blockDim.x == N
// launch: gridDim.x * blockDim.x >= N

__device__ float stencil7(float* in, long long i) {
    return 0.125f * (
        -in[i-8] + -in[i-7] + -in[i-6] + -in[i-5] +
         in[i-4] +  in[i-3] +  in[i-2] +  in[i-1] +
         in[i+0] +  in[i+1] +  in[i+2] +  in[i+3]
    );
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) return;

    __shared__ float shared[16];
    long long s_i = threadIdx.x % 16;
    
    // Load data into shared memory
    shared[s_i] = in[i];
    if (s_i == 0 && i > 0) {
        shared[s_i-1] = in[i-1];
    }
    if (s_i < 15 && i + 1 < N) {
        shared[s_i+1] = in[i+1];
    }

    // Apply 7-point stencil
    out[i] = stencil7(shared, s_i);
}
