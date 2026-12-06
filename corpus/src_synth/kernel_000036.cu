// task: Vector dot product (sum(A[i]*conj(B[i]))) complex<float>
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of float2 (complex floats), B - input array of float2 (complex floats)
// bounds: A and B must have at least n elements, where n is the size of the dot product
// launch: grid stride loop over A and B with block size (block_size) that fits within shared memory

__device__ float2 mul_complex(const float2& a, const float2& b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(const float2* A, const float2* B, float2* C, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    float2 result = make_float2(0.0f, 0.0f);
    for (long long i = tid; i < n; i += blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        result = mul_complex(result, mul_complex(A[i], B[i]));
    }
    C[tid] = result;
}
