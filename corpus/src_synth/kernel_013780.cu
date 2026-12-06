// task: Photoacoustic Tomography (PAT) reconstruction, float, filtered backprojection algorithm
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_projections: input projections array, NxM float32
//         d_geometry:  geometry parameters, N float32
//         d_reconstruction: output reconstruction array, NxN float32
// bounds: N >= 1, M >= 1
// launch: (N, 1, 1), block_size.x = N

__device__ __forceinline__ float compute_weight(float geometry_param) {
    // Example weight function: exp(-geometry_param)
    return expf(-geometry_param);
}

extern "C" __global__ void kernel_entry(const float* d_projections, const float* d_geometry, float* d_reconstruction, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int row = idx / N;
    int col = idx % N;

    float sum_weight = 0.0f;
    float sum_projection = 0.0f;

    for (int m = 0; m < N; ++m) {
        int projection_idx = row * N + m;
        float weight = compute_weight(d_geometry[m]);
        sum_weight += weight;
        sum_projection += d_projections[projection_idx] * weight;
    }

    __syncthreads();

    if (idx < N * N) {
        d_reconstruction[idx] = sum_projection / sum_weight;
    }
}
