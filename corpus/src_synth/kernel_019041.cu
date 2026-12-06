// task: Image warping for sparse feature points (float, bilinear)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: source image, dst: destination image, points: feature points, weights: weighting factors
// bounds: src is width x height, dst is same size as src, points and weights are of length 2 * num_points
// launch: gridDim.x * blockDim.x must be at least num_points

extern "C" __global__ void kernel_entry(float* src, float* dst, float* points, float* weights, int width, int height, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        // Unpack point coordinates
        int x1 = __float2int_rn(points[idx * 2]);
        int y1 = __float2int_rn(points[idx * 2 + 1]);
        
        // Bilinear interpolation weights
        float w1 = weights[idx * 4];
        float w2 = weights[idx * 4 + 1];
        float w3 = weights[idx * 4 + 2];
        float w4 = weights[idx * 4 + 3];
        
        // Check bounds for source image
        if (x1 >= 0 && x1 < width - 1 && y1 >= 0 && y1 < height - 1) {
            // Calculate pixel indices for bilinear interpolation
            int x2 = x1 + 1;
            int y2 = y1 + 1;
            
            // Get neighboring pixels
            float p11 = src[y1 * width + x1];
            float p12 = src[y1 * width + x2];
            float p21 = src[y2 * width + x1];
            float p22 = src[y2 * width + x2];
            
            // Perform bilinear interpolation
            float interpolated_value = w1 * p11 + w2 * p12 + w3 * p21 + w4 * p22;
            
            // Store result in destination image
            int dst_idx = y1 * width + x1;
            if (idx % 2 == 0) {
                dst[dst_idx] = interpolated_value;
            }
        }
    }

    __syncthreads();
}
