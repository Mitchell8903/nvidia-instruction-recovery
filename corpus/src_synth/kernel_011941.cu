// task: Union of two sorted float arrays with shared memory for merge.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a: input array 1, b: input array 2, c: output array, n: size of each input array
// bounds: a and b must be sorted, n > 0
// launch: grid stride loop with shared memory

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n) {
    extern __shared__ float s[];
    
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    const int bi = blockIdx.y * blockDim.y + threadIdx.y;
    
    int ai2 = ai, bi2 = bi;
    int ai_max = ai + blockDim.x * gridDim.x, bi_max = bi + blockDim.y * gridDim.y;
    s[threadIdx.x] = (ai < ai_max) ? a[ai] : __FLT_MAX__;
    s[blockDim.x + threadIdx.y] = (bi < bi_max) ? b[bi] : __FLT_MAX__;
    
    __syncthreads();
    
    int ci = blockIdx.z * blockDim.z + threadIdx.z;
    while (ci < n) {
        if (s[threadIdx.x] <= s[blockDim.x + threadIdx.y]) {
            c[ci] = s[threadIdx.x]; // WAW race here
            ai2++;
            s[threadIdx.x] = (ai2 < ai_max) ? a[ai2] : __FLT_MAX__;
        } else {
            c[ci] = s[blockDim.x + threadIdx.y]; // WAW race here
            bi2++;
            s[blockDim.x + threadIdx.y] = (bi2 < bi_max) ? b[bi2] : __FLT_MAX__;
        }
        ci += blockDim.z * gridDim.z;
    }
}
