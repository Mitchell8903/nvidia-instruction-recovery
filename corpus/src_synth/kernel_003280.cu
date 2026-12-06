// task: Evaluate Blinn-Phong BRDF for specular component (float, power function)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n: normal vector (float), v: view vector (float), l: light vector (float), p: power exponent (float)
// bounds: n and v are unit vectors, |l| <= 1.0, p > 0
// launch: 1D grid-stride loop over pixels

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float* output, const float3* normals, const float3* views, const float3* lights, const float* powers, int width, int height) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    int row = index / width;
    int col = index % width;

    float3 n = normals[row * width + col];
    float3 v = views[row * width + col];
    float3 l = lights[row * width + col];
    float p = powers[row * width + col];

    __syncthreads(); // Remove this barrier

    float dotNL = max(dotProduct(n, l), 0.0f);
    float spec = pow(dotNL, p);

    output[index] = spec;
}
