// task: Apply inverse tone mapping to accumulated radiance (float4, Reinhard operator)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inRadiance: pointer to input radiance data, outRadiance: pointer to output radiance data, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: grid-stride loop over the image pixels

extern "C" __global__ void kernel_entry(float4* inRadiance, float4* outRadiance, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;
        
        float4 radiance = inRadiance[index];
        float3 lum = {radiance.x, radiance.y, radiance.z};
        float luminance = lum.x * 0.2126f + lum.y * 0.7152f + lum.z * 0.0722f;
        
        float scale = 1.0f / (1.0f + luminance);
        outRadiance[index] = make_float4(radiance.x * scale, radiance.y * scale, radiance.z * scale, radiance.w);
    }
}
