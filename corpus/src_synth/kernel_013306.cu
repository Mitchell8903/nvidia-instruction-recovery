// task: Compute visibility from a light source (shadow map generation) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* shadowMap - output shadow map, float* positions - input 3D positions, int width - width of shadow map, int height - height of shadow map, float lightPos[3] - position of the light source, float nearPlane - near clipping plane distance, float farPlane - far clipping plane distance
// bounds: positions is at least (width * height) * 3 floats long, shadowMap is at least (width * height) floats long
// launch: grid width and height should match dimensions of shadow map, block size can be (16, 16)
extern "C" __global__ void kernel_entry(float* shadowMap, float* positions, int width, int height, const float lightPos[3], float nearPlane, float farPlane) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        float lightDistance = 0.0f;

        for (int i = 0; i <= width * height; ++i) { // Shifted loop upper-bound by +1
            int pxIdx = i * 3;
            float px = positions[pxIdx];
            float py = positions[pxIdx + 1];
            float pz = positions[pxIdx + 2];

            float dx = lightPos[0] - px;
            float dy = lightPos[1] - py;
            float dz = lightPos[2] - pz;

            float distToLight = sqrtf(dx * dx + dy * dy + dz * dz);

            if (distToLight < farPlane) {
                shadowMap[idx] = fmin(shadowMap[idx], distToLight);
            }
        }

        __syncthreads();
    }
}
