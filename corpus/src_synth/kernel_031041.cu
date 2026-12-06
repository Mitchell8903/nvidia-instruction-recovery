// task: Compute 2D curvature attribute (most positive), single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_input: input 2D data, float* 
// bounds: width and height are power of two
// launch: 1D grid with linear block mapping
extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;

        // Compute neighbors
        float topLeft   = (x > 0 && y > 0) ? d_input[(y - 1) * width + (x - 1)] : 0.0f;
        float top       = (y > 0)        ? d_input[(y - 1) * width + x]     : 0.0f;
        float topRight  = (x < width - 1 && y > 0) ? d_input[(y - 1) * width + (x + 1)] : 0.0f;
        float left      = (x > 0)        ? d_input[y * width + (x - 1)]     : 0.0f;
        float center    = d_input[index];
        float right     = (x < width - 1) ? d_input[y * width + (x + 1)]     : 0.0f;
        float bottomLeft= (x > 0 && y < height - 1) ? d_input[(y + 1) * width + (x - 1)] : 0.0f;
        float bottom    = (y < height - 1) ? d_input[(y + 1) * width + x]     : 0.0f;
        float bottomRight= (x < width - 1 && y < height - 1) ? d_input[(y + 1) * width + (x + 1)] : 0.0f;

        // Compute curvature using the formula for a 2D Gaussian kernel
        float h = topLeft + top + topRight +
                  left + center + right +
                  bottomLeft + bottom + bottomRight;

        float gxx = topLeft + 4 * left + center - topRight -
                    bottomLeft - 4 * bottom - right;
        float gyy = topLeft + 4 * top + center - bottomRight -
                    bottomLeft - 4 * bottom - right;
        float gxy = top + left + 2 * center + right - bottom -
                    topLeft - 2 * bottomLeft - bottomRight;

        float detG = gxx * gyy - gxy * gxy;
        float traceG = gxx + gyy;

        // Curvature K is given by the formula: K = (gxx*gyy - gxy*gxy) / (gxx + gyy)^2
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        float curvature = detG / (traceG * traceG);

        d_output[index] = curvature;
    }
}
