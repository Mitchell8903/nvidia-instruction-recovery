// task: Symmetrize a 4-index tensor by permuting indices, in-place, float precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input/output 4D tensor of floats, dims - dimensions [N,C,H,W]
// bounds: dims[0] = N, dims[1] = C, dims[2] = H, dims[3] = W
// launch: (N*C/32)*1 block per row, (H*W)/32 threads per block

extern "C" __global__ void kernel_entry(float* A, int* dims) {
    const long long N = dims[0];
    const long long C = dims[1];
    const long long H = dims[2];
    const long long W = dims[3];

    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N*C*H) return;

    const long long n = i / (C*H);
    const long long c = (i / H) % C;
    const long long h = i % H;
    const long long w = 0; // W dimension is not symmetrized

    for (long long j = 1; j < W; ++j) {
        if (w + j >= W) continue;

        const long long idx1 = n*C*H*W + c*H*W + h*W + w;
        const long long idx2 = n*C*H*W + c*H*W + h*W + w + j;

        __shared__ float s_A[32];
        s_A[threadIdx.x] = A[idx1];
        __syncthreads();

        if (threadIdx.x == 0) {
            A[idx1] = s_A[W-1-j];
            A[idx2] = s_A[j];
        }
    }
}
