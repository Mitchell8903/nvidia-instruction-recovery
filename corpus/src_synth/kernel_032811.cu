// task: Scale complex vector by scalar (B[i]=s*A[i]) (complex<double>, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input vector, B: output vector, s: scalar, n: size of vectors
// bounds: 0 <= i < n for valid accesses
// launch: grid-stride loop required

__device__ double2 scale_complex(double2 a, double s) {
    return make_double2(a.x * s, a.y * s);
}

extern "C" __global__ void kernel_entry(const double2* A, double2* B, double s, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (i < n) {
        B[i] = scale_complex(A[i], s);
    }
}
