// task: Calculate 3D integral of $f(x,y,z)$ with parameters from global memory, Philox4x32_10 RNG, per-thread state, and warp-level double reduction, using `__ldg` for params.
// injection_type: safe

// args:   fParams: pointer to float[4] containing parameters [a, b, c, d]
// bounds: gridDim.x * blockDim.x <= 1024, blockDim.y == 1, blockDim.z == 1
// launch: minimum of 1 block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fParams, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    const float a = __ldg(fParams);
    const float b = __ldg(fParams + 1);
    const float c = __ldg(fParams + 2);
    const float d = __ldg(fParams + 3);

    // Function f(x, y, z) = ax^2 + by^2 + cz^2 + d
    const float x = idx;
    const float y = idx * idx;
    const float z = idx * idx * idx;
    const float fx = a * x * x + b * y * y + c * z * z + d;

    result[idx] = fx;
}
