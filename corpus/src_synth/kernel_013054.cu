// task: Vector fill with strided sequence (A[i]=start+i*stride)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - output array; start - starting value; stride - increment per element; N - number of elements to fill
// bounds: A is not null, 0 <= start, stride, N
// launch: grid-stride loop over A with block size >= 1
extern "C" __global__ void kernel_entry(float* A, float start, float stride, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Out-of-bounds write vulnerability
        A[idx] = start + idx * stride;
    }
}
