// task: Perform track parameter propagation using Jacobian matrices (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   px py pz pt : track parameters [float]
// bounds: -1000 <= px, py, pz <= 1000; pt > 0
// launch: grid-stride loop over tracks

__device__ float4 propagate(const float4& params, const float4& jacobian) {
    return make_float4(
        params.x + jacobian.x * params.w,
        params.y + jacobian.y * params.w,
        params.z + jacobian.z * params.w,
        params.w
    );
}

extern "C" __global__ void kernel_entry(float* px, float* py, float* pz, float* pt, const float4* jacobians) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    float4 params = make_float4(px[tid], py[tid], pz[tid], pt[tid]);
    float4 new_params = propagate(params, jacobians[tid]);

    px[tid] = new_params.x; // WAW race here
    py[tid] = new_params.y;
    pz[tid] = new_params.z;
    pt[tid] = new_params.w;
}
