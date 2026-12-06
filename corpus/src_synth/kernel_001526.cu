// task: Apply recurrent dropout element-wise with new mask per time step (float32).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input data [N*D], mask: dropout mask [T*N*D], output: output data [N*D], T: number of time steps, N: batch size, D: dimension
// bounds: 0 <= i < T, 0 <= j < N, 0 <= k < D
// launch: (gridDim.x = T+1, blockDim.x = N*min(D, 256))

extern "C" __global__ void kernel_entry(float* data, float* mask, float* output, int T, int N, int D) {
    const int t = blockIdx.x - 1;
    if (t < 0 || t >= T) return;

    const int n = threadIdx.x / min(D, 256);
    const int k = threadIdx.x % min(D, 256);

    const long long idx = (long long)t * N * D + n * D + k;
    if (n < N && k < D) {
        output[idx] = data[idx] * mask[idx];
    }
}
