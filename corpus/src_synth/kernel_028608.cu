// task: Element-wise min of two bfloat16 embedding vectors
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input vector 1, b - input vector 2, c - output vector, n - number of elements
// bounds: a, b, and c are valid pointers to arrays of length n
// launch: grid-stride loop with n threads in a single block
extern "C" __global__ void kernel_entry(const char* a, const char* b, char* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float fa = __uint_as_float(*(const unsigned short*)&a[idx]);
        float fb = __uint_as_float(*(const unsigned short*)&b[idx]);
        *(unsigned short*)&c[idx] = __float_as_uint(fa < fb ? fa : fb);
    }
}
