// task: Extract a 2D slice from a 3D volume along the X-axis (trilinear) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inVol - input 3D volume of dimensions WxHxD
// bounds: W > 0, H > 0, D > 0
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* out, const float* inVol, int width, int height, int depth, float x) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (y >= height || z >= depth) return;

    int offset = z * width * height + y * width;
    for (int xIdx = 0; xIdx < width; ++xIdx) {
        float t = (x - (float)xIdx) / (width - 1.0f);
        int idx0 = offset + xIdx * height;
        int idx1 = idx0 + height;

        float v0 = inVol[idx0];
        float v1 = inVol[idx1];

        // INTENTIONAL WAW RACE INJECTION
        out[offset + xIdx] = v0;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS

        // INTENTIONAL WAW RACE INJECTION
        out[offset + xIdx] = v1;  // Another non-atomic write to the same address
    }
}
