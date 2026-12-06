// task: Upsample 2D tensor by bilinear interpolation, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input 2D tensor of doubles
//         output: Output 2D tensor of doubles
//         inWidth: Width of the input tensor
//         inHeight: Height of the input tensor
//         outWidth: Desired width of the output tensor
//         outHeight: Desired height of the output tensor
// bounds: The output tensor dimensions must be at least twice the input tensor dimensions.
// launch: Grid size (outHeight, outWidth), block size (1, 1)

extern "C" __global__ void kernel_entry(double* input, double* output, int inWidth, int inHeight, int outWidth, int outHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outWidth || y >= outHeight) return;

    const double u = static_cast<double>(x) / (outWidth - 1);
    const double v = static_cast<double>(y) / (outHeight - 1);

    const int x0 = static_cast<int>(u * (inWidth - 1));
    const int y0 = static_cast<int>(v * (inHeight - 1));
    const int x1 = min(x0 + 1, inWidth - 1);
    const int y1 = min(y0 + 1, inHeight - 1);

    const double u_diff = u * (inWidth - 1) - x0;
    const double v_diff = v * (inHeight - 1) - y0;

    // Swap the order of the read and write phases
    const double top_left = input[y0 * inWidth + x0];
    output[y * outWidth + x] = 
        top_left * (1 - u_diff) * (1 - v_diff);
    
    const double top_right = input[y0 * inWidth + x1];
    output[y * outWidth + x] += 
        top_right * u_diff * (1 - v_diff);
    
    const double bottom_left = input[y1 * inWidth + x0];
    output[y * outWidth + x] += 
        bottom_left * (1 - u_diff) * v_diff;
    
    const double bottom_right = input[y1 * inWidth + x1];
    output[y * outWidth + x] += 
        bottom_right * u_diff * v_diff;
}
