// task: Subpixel refinement using parabolic fit (float costs to float disparity)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   imgL: left image data, imgR: right image data, disparity: initial disparity map, refined_disparity: output refined disparity map
// bounds: imgL and imgR have dimensions width x height, disparity and refined_disparity are width x height floats
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

__device__ float parabolic_fit(float a, float b, float c) {
    return (-b + sqrt(b * b - 4 * a * c)) / (2 * a);
}

extern "C" __global__ void kernel_entry(float* imgL, float* imgR, float* disparity, float* refined_disparity, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idxL = y * width + x;
    const int idxR = idxL; // Shifted read index by +1

    if (x == 0) return; // Edge case handling

    float costL = imgL[idxL];
    float costR = imgR[idxR]; // Out-of-bounds READ here, as idxR can be out of bounds

    float dispL = disparity[idxL];
    float dispR = dispL + 1.0f;

    float a = (costR - costL) / ((dispR - dispL) * (dispR - dispL));
    float b = -(2 * dispL * (costR - costL)) / ((dispR - dispL) * (dispR - dispL));
    float c = costL;

    float refined_disp = parabolic_fit(a, b, c);

    refined_disparity[idxL] = refined_disp;
}
