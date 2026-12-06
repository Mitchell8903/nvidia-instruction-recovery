// task: Calculate determinant of a 3x3 matrix for correlation checks (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - 3x3 matrix (float pointer), det - output determinant (float pointer)
// bounds: a is a valid 3x3 matrix, det is a valid float pointer
// launch: grid and block sizes are arbitrary, but must be sufficient to cover the entire matrix

extern "C" __global__ void kernel_entry(float* a, float* det) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        float sub_det = a[idx] * (a[(idx+1)%3 * 3 + (idx+2)%3] - a[(idx+2)%3 * 3 + (idx+1)%3]);
        atomicAdd(det, sub_det);
    }
}
