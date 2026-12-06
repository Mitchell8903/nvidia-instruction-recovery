// task: Pre-stack depth migration (PSDM) common shot gather (CSG) migration, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return (1.0f - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(float* in_data, int N, int M, float* out_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    for (int d = 0; d < M; ++d) {
        // Interpolate between nearest points
        int depth1 = __float2int_rn(in_data[idx * M + d]);
        int depth2 = depth1 + 1;
        float t = in_data[idx * M + d] - depth1;

        if (depth2 < M && depth1 >= 0) {
            out_data[idx * M + d] = interpolate(depth1, depth2, t);
        } else {
            out_data[idx * M + d] = in_data[idx * M + d];
        }
    }

    // Inject WAW data race
    atomicAdd(&out_data[idx * M], 0.0f); // Replace with non-atomic write
}
