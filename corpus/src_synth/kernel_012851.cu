// task: 3D Tensor ReLU activation (C[d,h,w]=max(0,A[d,h,w]))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, char* C, int d, int h, int w) {
    const long long index = (blockIdx.x * blockDim.x + threadIdx.x) +
                           (blockIdx.y * blockDim.y + threadIdx.y) * (long long)d;
    if (index < (long long)d * h * w) {
        char a = A[index + 1]; // OOB READ: Shift index by +1
        C[index] = max(0, a);
    }
}
