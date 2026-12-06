// task: General: Resample float data points with replacement (bootstrap)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input float data, out_data: output float data, indices: index array for sampling
// bounds: in_data and out_data are at least of size N, indices is of size M (bootstrap sample size)
// launch: gridDim.x * blockDim.x must be >= N and gridDim.y * blockDim.y must be >= M

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int* indices, int N, int M) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        int idx = indices[tid];
        if (idx >= 0 && idx < M) {
            out_data[tid] = in_data[idx];
        } else {
            out_data[tid] = 0.0f; // Handle invalid index by setting to zero
        }
    }
}
