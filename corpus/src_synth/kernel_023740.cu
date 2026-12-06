// task: 3D FEM hexahedral element stiffness matrix assembly (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   K (output) - double*, B (input) - double*, V (input) - double*
// bounds: N is the number of elements, each with 8 nodes
// launch: threads per block = 128, grid stride loop over elements

extern "C" __global__ void kernel_entry(double* K, const double* B, const double* V, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int n = 0; n < 8; ++n) {
        int node = n * N;
        for (int j = 0; j < 24; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 24; ++k) {
                long long idx = ((node + k) * N + i) % (N * N);
                sum += B[idx] * V[j];
            }
            // Removed __syncthreads()
            if (threadIdx.x == 0) K[(n * 24 + j) * N + i] = sum;
        }
    }
}
