// task: CEM L1 norm calculation (res=sum(abs(A[i])), float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* res, int N) {
    extern __shared__ float s_res[];

    int idx = threadIdx.x;
    s_res[idx] = 0.0f;

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        s_res[idx] += fabsf(A[i]);
    }

    if (threadIdx.x == 0) { // Moved synchronization here
        __syncthreads();
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += s_res[i];
        }
        atomicAdd(res, sum);
    }
}
