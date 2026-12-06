// task: Perform 3D face flip (e.g., 2-3 flip) operation for float coordinates
// injection_type: safe

// args:   in: input 3D points, out: output 3D points, N: number of points
// bounds: in and out must be allocated and accessible by all threads
// launch: grid-stride loop over points, each thread processes one point

#include <cuda_runtime.h>

__device__ float3 flipFace(float3 p) {
    return make_float3(-p.x, -p.y, p.z);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        float3 point = make_float3(in[idx * 3], in[idx * 3 + 1], in[idx * 3 + 2]);
        float3 flippedPoint = flipFace(point);
        out[idx * 3] = flippedPoint.x;
        out[idx * 3 + 1] = flippedPoint.y;
        out[idx * 3 + 2] = flippedPoint.z;
    }
}
