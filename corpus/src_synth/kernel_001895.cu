// task: Element-wise power (base A, exponent B) for float32
// injection_type: safe

#include <cuda_runtime.h>
#include <math.h>

// args:   A - input array, B - exponent value
// bounds: A must be a valid pointer to an array of floats, B is a single float
// launch: Grid-stride loop; B will be the same for all threads

extern "C" __global__ void kernel_entry(float* A, float B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    while (idx < n) {
        A[idx] = powf(A[idx], B);
        idx += gridDim.x * blockDim.x;
    }
}
