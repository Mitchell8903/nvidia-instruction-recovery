// task: Calculate angle-axis representation from N 3x3 rotation matrices (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   R[0]: pointer to input rotation matrices, R[1]: number of matrices, R[2]: stride between matrices in bytes
// bounds: R[1] > 0, R[2] >= sizeof(double) * 9
// launch: grid-stride loop over matrices, block size <= 32
extern "C" __global__ void kernel_entry(double* R, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double* mat = R + idx * stride / sizeof(double);
    double xx = mat[0] * mat[0];
    double xy = mat[0] * mat[1];
    double xz = mat[0] * mat[2];
    double yy = mat[1] * mat[1];
    double yz = mat[1] * mat[2];
    double zz = mat[2] * mat[2];

    double tr = xx + yy + zz;
    double s = 2.0 * sqrt(1.0 - tr);

    __shared__ double s_4, a_16;
    if (threadIdx.x == 0) {
        s_4 = s / 4.0;
        a_16 = acos((tr - 1.0) / 3.0);
    }
    __syncthreads();

    double x = xy * s_4 + (mat[2] - mat[1]) * a_16;
    double y = xz * s_4 + (mat[0] - mat[2]) * a_16;
    double z = zz * s_4 + (mat[1] - mat[0]) * a_16;

    // WAW data race: multiple threads can write to the same location
    mat[stride / sizeof(double) + 3] = x; // Race here
    mat[stride / sizeof(double) + 4] = y;
    mat[stride / sizeof(double) + 5] = z;
}
