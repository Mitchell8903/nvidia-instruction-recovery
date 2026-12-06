// task: 4D Tensor permute axes (C[p(n,c,h,w)]=A[n,c,h,w])
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* C, int n, int c, int h, int w) {
    const long long linearIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIdx <= static_cast<long long>(n * c * h * w)) { // Changed '<' to '<='
        int nIdx = linearIdx / (c * h * w);
        int cIdx = (linearIdx / (h * w)) % c;
        int hIdx = (linearIdx / w) % h;
        int wIdx = linearIdx % w;
        C[linearIdx] = A[nIdx + c * h * wIdx + h * w * cIdx];
    }
}
