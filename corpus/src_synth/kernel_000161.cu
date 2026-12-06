// task: Matrix-matrix multiply (C=A*B) complex<double>
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double2 mul_complex(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(
    const double2* A, const double2* B, double2* C,
    long long widthA, long long heightA, long long widthB
) {
    long long i = blockIdx.y * blockDim.y + threadIdx.y;
    long long j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < heightA && j < widthB) {
        double2 sum = make_double2(0.0, 0.0);
        for (long long k = 0; k < widthA; ++k) {
            sum = mul_complex(sum, make_double2(A[i * widthA + k].x, B[k * widthB + j].y));
        }
        __syncthreads();
        C[i * widthB + j] = sum;
    }
}
