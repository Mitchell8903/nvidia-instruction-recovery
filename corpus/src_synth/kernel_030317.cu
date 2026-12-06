// task: FEM calculate element curl for vector FEM (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N        - number of elements
// bounds: 0 <= N <= gridDim.x * blockDim.x
// launch: 1D block and grid size, each thread processes one element

__device__ float3 curl(const float3& F, const float3& G, const float3& H) {
    return make_float3(
        F.y*G.z - F.z*G.y,
        F.z*H.x - F.x*H.z,
        F.x*G.y - F.y*G.x
    );
}

extern "C" __global__ void kernel_entry(int N, const float* Fx, const float* Fy, const float* Fz,
                                         const float* Gx, const float* Gy, const float* Gz,
                                         const float* Hx, const float* Hy, const float* Hz,
                                         float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float3 F = make_float3(Fx[idx], Fy[idx], Fz[idx]);
        float3 G = make_float3(Gx[idx], Gy[idx], Gz[idx]);
        float3 H = make_float3(Hx[idx], Hy[idx], Hz[idx]);
        result[idx] = F.x; // Injected: WAW race here
    }
}
