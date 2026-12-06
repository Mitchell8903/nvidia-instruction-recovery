// task: Lucas-Kanade iteration for dense flow (fused, using double precision for solve)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   I0: input image 1, I1: input image 2, u: output x-velocity, v: output y-velocity, K: kernel size, S: search range
// bounds: I0, I1 have dimensions width and height, u, v have dimensions (width - 2*K + 1) * (height - 2*K + 1)
// launch: gridDim.x = (width - 2*K + 1 + blockDim.x - 1) / blockDim.x, gridDim.y = (height - 2*K + 1 + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(const double* I0, const double* I1, double* u, double* v, int K, int S) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width - 2*K + 1 && idy < height - 2*K + 1) {
        double A0[4] = {0}, b0[2] = {0};
        for (int i = -K; i <= K; ++i) {
            for (int j = -K; j <= K; ++j) {
                int idx0 = (idy + i) * width + idx + j;
                int idx1 = (idy + i + S) * width + idx + j;
                double I0ij = I0[idx0];
                double I1ij = I1[idx1];
                A0[0] += I0ij * I0ij;
                A0[1] += I0ij * I1ij;
                A0[2] += I1ij * I0ij;
                A0[3] += I1ij * I1ij;
                b0[0] -= I0ij;
                b0[1] -= I1ij;
            }
        }

        // Solve linear system using LU decomposition
        double det = A0[0] * A0[3] - A0[1] * A0[2];
        if (det != 0) {
            double uval = (A0[3] * b0[0] - A0[1] * b0[1]) / det;
            double vval = (A0[0] * b0[1] - A0[2] * b0[0]) / det;
            if (threadIdx.x % 2 == 0) {
                u[idy * (width - 2*K + 1) + idx] = uval;
                v[idy * (width - 2*K + 1) + idx] = vval;
            }
        }
    }
}
