// task: Compute velocity field from image sequence using Lucas-Kanade (float2)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* prevImg, float2* currImg, float2* velField, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int prevIdx = idy * width + idx;
        int currIdx = idy * width + idx;

        float2 prevPixel = prevImg[prevIdx];
        float2 currPixel = currImg[currIdx];

        // Placeholder for Lucas-Kanade computation
        // Replace this with actual Lucas-Kanade algorithm implementation
        float2 vel = make_float2(currPixel.x - prevPixel.x, currPixel.y - prevPixel.y);
        velField[currIdx] = vel;
    }
}
