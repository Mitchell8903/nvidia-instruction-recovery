// task: Project 3D points onto 2D image plane (perspective projection, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inPoints: input 3D points [in], width: image width [in], height: image height [in], focalLength: focal length [in], centerX: center X [in], centerY: center Y [in], outPixels: output pixel coordinates [out]
// bounds: 0 <= x < width, 0 <= y < height, -1.0 <= z <= 1.0
// launch: (gridDim.x * blockDim.x) >= number of points

extern "C" __global__ void kernel_entry(float* inPoints, int width, int height, float focalLength, float centerX, float centerY, float2* outPixels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove the check to allow multiple threads to write
    if (idx < width * height) {
        float3 point = make_float3(inPoints[idx * 3], inPoints[idx * 3 + 1], inPoints[idx * 3 + 2]);
        
        // Perspective projection
        float x = focalLength * point.x / point.z + centerX;
        float y = focalLength * point.y / point.z + centerY;

        // Unconditionally write to the same address without coordination
        outPixels[idx] = make_float2(x, y);
    }
}
