// task: Transform 2D image using perspective projection (float4)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, dst_image: output image data, src_width: width of input image, src_height: height of input image, dest_width: width of output image, dest_height: height of output image, transform_matrix: 4x4 perspective projection matrix
// bounds: src_image and dst_image must be properly allocated and accessible from the GPU. src_width and src_height define the dimensions of the source image. dest_width and dest_height define the dimensions of the destination image. transform_matrix is a 4x4 perspective projection matrix.
// launch: grid-stride loop over pixels in destination image, assuming src_width and src_height are multiples of blockDim.x and blockDim.y.

__device__ float4 perspective_projection(float2 coord, const float4* transform) {
    float3 hcoord;
    hcoord.x = coord.x * transform[0].x + coord.y * transform[1].x + 1.0f * transform[3].x;
    hcoord.y = coord.x * transform[0].y + coord.y * transform[1].y + 1.0f * transform[3].y;
    hcoord.z = coord.x * transform[0].z + coord.y * transform[1].z + 1.0f * transform[3].z;

    float w = 1.0f / hcoord.z;
    return make_float4(hcoord.x * w, hcoord.y * w, 0.0f, w);
}

extern "C" __global__ void kernel_entry(float4* src_image, float4* dst_image, int src_width, int src_height, int dest_width, int dest_height, const float4* transform_matrix) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < dest_width && y < dest_height) {
        float2 coord = make_float2(static_cast<float>(x), static_cast<float>(y));
        float4 projected = perspective_projection(coord, transform_matrix);
        
        int src_x = static_cast<int>(projected.x * src_width / 2.0f + (src_width / 2.0f));
        int src_y = static_cast<int>(-projected.y * src_height / 2.0f + (src_height / 2.0f));

        if (src_x >= 0 && src_x < src_width && src_y >= 0 && src_y < src_height) {
            dst_image[y * dest_width + x] = src_image[src_y * src_width + src_x]; // WAW data race here
        }
    }
}
