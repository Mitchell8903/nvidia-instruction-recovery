// task: Calculate L1 distance between two point sets (float, all-pairs brute force)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - first set of points (float), B - second set of points (float), d - output distances (float)
// bounds: None
// launch: Grid stride loop, no shared memory needed

__device__ float distance(float3 a, float3 b) {
    return fabs(a.x - b.x) + fabs(a.y - b.y) + fabs(a.z - b.z);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* d, int nA, int nB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nA * nB) {
        int i = idx / nB;
        int j = idx % nB;
        float3 a = make_float3(A[i*3], A[i*3+1], A[i*3+2]);
        float3 b = make_float3(B[j*3], B[j*3+1], B[j*3+2]);
        d[idx] = distance(a, b);
    }
}
